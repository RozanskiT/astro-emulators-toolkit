"""Direct interpolation, joint training and bundle contracts of the experimental model."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from astro_emulators_toolkit import Emulator
from astro_emulators_toolkit.bundle import write_model_card
from astro_emulators_toolkit.config import OptimConfig
from astro_emulators_toolkit.data import TreeArrayDataset
from astro_emulators_toolkit.experimental.models.spectral_basis_mlp import (
    SpectralBasisMLP,
    SpectralBasisMLPConfig,
    make_fixed_grid_apply,
    make_native_apply,
)
from astro_emulators_toolkit.presets import (
    transformer_payne_flux,
    transformer_payne_intensity,
)
from astro_emulators_toolkit.resolver import get_supported_experimental_model_names

jax.config.update("jax_enable_x64", True)
FAMILY = "experimental/spectral_basis_mlp"


@pytest.mark.parametrize("channels", [1, 2])
def test_segmented_interpolation_and_gradients(channels):
    cfg = SpectralBasisMLPConfig(
        grid_segments=((0, 2, 3), (4, 7, 3)),
        rank=1,
        hidden_sizes=(4,),
        channels=channels,
        log10_bounds=(0, 2),
    )
    model = SpectralBasisMLP(in_dim=1, out_dim=1, cfg=cfg, rngs=nnx.Rngs(1))
    log_i = np.array([0, 1, 0, 2, 0, 1], dtype=np.float32)
    model.mean[...] = jnp.asarray(np.repeat(log_i, channels))
    context = jnp.zeros((2, 1), dtype=jnp.float32)
    w = jnp.array([7.0, 0.0, 0.5, 1.0, 2.0, 3.0, -0.1, 4.0, 5.5, 7.1, 0.5])
    expected = np.log10([10, 1, 5.5, 10, 1, np.nan, np.nan, 100, 1, np.nan, 5.5]) / 2
    expected = np.stack((expected, expected[::-1]))
    if channels > 1:
        expected = np.repeat(expected[..., None], channels, axis=-1)
    y = model.predict_queries(context, jnp.stack((w, w[::-1])))
    np.testing.assert_allclose(y, expected, atol=1e-6, equal_nan=True)
    shared = model.predict_queries(context, w)
    for row in shared:
        np.testing.assert_allclose(row, expected[0], atol=1e-6, equal_nan=True)

    def query(q):
        return model.predict_one(context, q).sum()

    # Analytic left/right segment endpoint slopes in canonical log units.
    slopes = jax.grad(query)(jnp.array([0.0, 7.0]))
    np.testing.assert_allclose(
        slopes, channels * np.array([9.0, 6.0 / 10]) / (2 * np.log(10)), rtol=2e-6
    )


@pytest.mark.parametrize("channels", [1, 2])
def test_joint_fit_frozen_jax_and_bundle(tmp_path, channels):
    wave = np.linspace(0, 1, 12)
    p = np.random.default_rng(8).uniform(size=(16, 3)).astype("f")
    y = np.sin(wave + p[:, :1]).astype("f")
    preset = transformer_payne_flux if channels == 1 else transformer_payne_intensity
    cfg = preset(profile="smoke", workdir=str(tmp_path / "run"))
    params = dict(
        grid_segments=[[0, 1, 12]],
        rank=2,
        channels=channels,
        hidden_sizes=[8],
    )
    cfg = replace(
        cfg,
        model=replace(
            cfg.model, name=FAMILY, params=params, init_hints={"parameter_dim": 3}
        ),
        optim=OptimConfig(name="adam", lr=0.005),
        training=replace(cfg.training, num_steps=2, batch_size=4),
    )
    emu = Emulator.from_config(cfg)
    if channels == 1:
        transform = emu.make_device_batch_transform(
            wavelength_grid=wave, n_wavelength=4, eval_wavelength_grid=wave[:4]
        )
        ds = TreeArrayDataset(x={"parameters": p}, y={"flux": y})
    else:
        transform = emu.make_device_batch_transform(
            mode="intensity",
            common_waves={"lines": wave, "continuum": wave},
            n_wavelength=4,
            eval_wavelength_grid=wave[:4],
            output_order=("lines", "continuum"),
        )
        ds = TreeArrayDataset(x={"parameters": p}, y={"lines": y, "continuum": 2 * y})
    core = emu.params["core_model"]
    basis = np.array(core["basis"])
    kernel = np.array(core["head"]["layers"][0]["kernel"])
    h = emu.fit(ds, callbacks=[], device_batch_transform=transform)
    assert np.isfinite(h.logs["training_loss"]).all()
    core = emu.params["core_model"]
    assert np.any(core["basis"] != basis) and np.any(
        core["head"]["layers"][0]["kernel"] != kernel
    )
    x = {"parameters": p[:2], "wavelengths": np.stack([wave, wave[::-1]])}
    expected = emu.predict(x)["flux"]
    path = emu.save_bundle(tmp_path / "bundle")
    loaded = Emulator.from_bundle(path)
    np.testing.assert_array_equal(loaded.predict(x)["flux"], expected)
    assert loaded.model_family_id == "experimental_spectral_basis_mlp_v1"
    card = write_model_card(path).read_text()
    assert "JAX_ENABLE_X64=1" in card and "astro-emulators-toolkit>=0.2.3" in card
    frozen = loaded.make_frozen_apply(jit=True)
    np.testing.assert_allclose(frozen(x)["flux"], expected, rtol=2e-5, atol=2e-6)
    g = jax.grad(lambda q: frozen({**x, "parameters": q})["flux"].sum())(
        jnp.asarray(p[:2])
    )
    assert np.isfinite(g).all() and np.any(g != 0)


@pytest.mark.parametrize(
    "segments", [[], [[0, 1, 1]], [[0, 1, 3], [1, 2, 3]], [[1, 0, 3]]]
)
def test_bad_grid(segments):
    with pytest.raises(ValueError):
        SpectralBasisMLPConfig(grid_segments=segments, rank=1)


@pytest.mark.parametrize("parameter_dim", [2, 11])
def test_native_intensity_and_off_grid_prediction_from_bundle(tmp_path, parameter_dim):
    preset = transformer_payne_flux(profile="smoke")
    cfg = replace(
        preset,
        model=replace(
            preset.model,
            name=FAMILY,
            params={"grid_segments": [[1.0, 2.0, 128]], "log10_bounds": [-2.0, 3.0]},
            init_hints={"parameter_dim": parameter_dim},
        ),
    )
    loaded = Emulator.from_bundle(
        Emulator.from_config(cfg).save_bundle(tmp_path / "bundle")
    )
    assert FAMILY in get_supported_experimental_model_names()
    core = nnx.merge(loaded.graphdef, loaded.params, loaded.model_state).core_model
    assert core.basis.shape == (128, 128)
    assert core.head.layers[0].kernel.shape[0] == parameter_dim
    labels = jnp.linspace(-2, 3, 2 * parameter_dim, dtype=jnp.float32).reshape(
        2, parameter_dim
    )
    np.testing.assert_array_equal(core.prepare_context(labels), core.head(labels))
    native = make_native_apply(loaded, linear_intensity=True)(labels)
    frozen = loaded.make_frozen_apply()
    q = jnp.array([[1 + 32.5 / 127, 0.9]], dtype=jnp.float64)
    scaled = frozen({"parameters": labels, "wavelengths": q})["flux"]
    expected = (native[:, 32] + native[:, 33]) / 2
    np.testing.assert_allclose(10 ** (5 * scaled[:, 0] - 2), expected, rtol=2e-6)
    assert np.isnan(scaled[:, 1]).all()


@pytest.mark.parametrize("key", ["features", "interpolation"])
def test_reject_unknown_model_settings(key):
    with pytest.raises(ValueError, match=key):
        SpectralBasisMLPConfig.from_dict(
            {"grid_segments": [[0, 1, 128]], key: "custom"}
        )


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("log10_bounds", [None, [-2.0, 3.0]])
def test_fixed_grid_apply_matches_canonical_call(channels, log10_bounds):
    preset = transformer_payne_flux if channels == 1 else transformer_payne_intensity
    cfg = preset(profile="smoke")
    params = {
        "grid_segments": [[1.0, 2.0, 64], [2.5, 3.0, 32]],
        "rank": 8,
        "channels": channels,
        "hidden_sizes": [16],
    }
    if log10_bounds is not None:
        params["log10_bounds"] = log10_bounds
    cfg = replace(
        cfg,
        model=replace(
            cfg.model, name=FAMILY, params=params, init_hints={"parameter_dim": 3}
        ),
    )
    emu = Emulator.from_config(cfg)
    core = nnx.merge(emu.graphdef, emu.params, emu.model_state).core_model
    # In-segment, knot, segment-end, gap and out-of-range queries.
    q = jnp.array([1.0, 1.31, 2.0, 2.2, 2.5, 2.77, 3.0, 0.5, 3.1], dtype=jnp.float64)
    labels = jnp.asarray(
        np.random.default_rng(3).uniform(-1, 1, size=(4, 3)), dtype=jnp.float32
    )
    expected = np.asarray(core((labels, q)))
    apply = make_fixed_grid_apply(emu, q)
    for fn in (apply, jax.jit(apply)):
        y = np.asarray(fn(labels))
        assert y.shape == expected.shape
        np.testing.assert_allclose(y, expected, rtol=2e-5, atol=2e-6, equal_nan=True)
    assert np.isnan(y[:, [3, 7, 8]]).all() and np.isfinite(y[:, :3]).all()
    g = jax.grad(lambda x: jnp.nansum(apply(x)))(labels)
    assert np.isfinite(g).all() and np.any(g != 0)


def test_fixed_grid_apply_rejects_per_row_wavelengths():
    preset = transformer_payne_flux(profile="smoke")
    cfg = replace(
        preset,
        model=replace(
            preset.model,
            name=FAMILY,
            params={"grid_segments": [[0.0, 1.0, 16]], "rank": 2},
            init_hints={"parameter_dim": 3},
        ),
    )
    with pytest.raises(ValueError, match="queries"):
        make_fixed_grid_apply(Emulator.from_config(cfg), np.zeros((2, 4)))
