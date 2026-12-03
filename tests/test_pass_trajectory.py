"""CPU-sized tests of the trajectory adapter and the real LoopedQwen38 forward."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx_lm.models.qwen3_5 import Model, ModelArgs

from looped_qwen38 import LoopConfig, LoopedQwen38
from pass_trajectory import PassTrajectoryGate, attach_pass_trajectory, load_pass_trajectory


def states(dtype):
    return [mx.array(value, dtype=dtype)[None] for value in (
        [[1, 2, -1], [1, 0, 2]], [[2, 1, 1], [3, 0, 1]], [[4, 1, 2], [6, -1, 0]],
    )]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_identity_gradient_and_norm(dtype):
    h = states(dtype)
    gate = PassTrajectoryGate()
    assert mx.array_equal(gate(h), h[-1]).item()
    grads = nn.value_and_grad(gate, lambda: gate(h).astype(mx.float32)[0, :, 0].sum())()[1]
    assert mx.all(mx.isfinite(grads["weight"]) & (grads["weight"] != 0)).item()
    gate.weight = mx.array([0.1, 0.7, -0.5])
    out = gate(h)
    assert out.dtype == dtype and not mx.array_equal(out, h[-1]).item()
    norm = lambda a: mx.sqrt(mx.mean(a.astype(mx.float32).square(), axis=-1))
    assert mx.allclose(norm(out), norm(h[-1]), rtol=5e-3).item()
    assert mx.array_equal(gate([h[0], h[-1], h[-1]]), h[-1]).item()
    zeros = mx.zeros_like(h[-1])
    assert mx.array_equal(gate([zeros, zeros, zeros]), zeros).item()


def test_scalar_control_and_checkpoint(tmp_path):
    h = states(mx.float32)
    gate = PassTrajectoryGate(scalar_only=True)
    grads = nn.value_and_grad(gate, lambda: gate(h)[..., 0].sum())()[1]["weight"].tolist()
    assert grads[0] != 0 and grads[1:] == [0, 0]
    gate.weight = mx.array([0.3, 0., 0.])
    path = tmp_path / "scalar.json"
    gate.save(path)
    restored = gate.load(path)
    assert restored.scalar_only and mx.array_equal(restored(h), gate(h)).item()
    record = json.loads(path.read_text())
    record["weight"] = [0, 1]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        gate.load(path)


def test_coefficients_track_direction_and_relative_size():
    gate = PassTrajectoryGate()
    gate.weight = mx.array([0., 1., 0.])
    first = mx.zeros((1, 3, 2))
    second = mx.ones_like(first)
    last = mx.array([[[2., 2.], [0., 0.], [2., 0.]]])
    core = [first, second, last]
    positive, negative, orthogonal = gate.coefficient(core).reshape(-1).tolist()
    assert 0 < positive <= gate.MAX_COEFFICIENT and negative == -positive
    assert orthogonal == 0.
    gate.weight = mx.array([0., 0., 1.])
    assert mx.all(gate.coefficient(core) == 0).item()
    assert mx.all(gate.coefficient([first, second, last + 4]) > 0).item()


def tiny_model():
    mx.random.seed(10)
    text = dict(model_type="qwen3_5_text", hidden_size=32, intermediate_size=48,
                num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, vocab_size=64, rms_norm_eps=1e-6, full_attention_interval=1,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
                linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=64,
                rope_parameters=dict(rope_type="default", rope_theta=10000, partial_rotary_factor=1.))
    base = Model(ModelArgs.from_dict(dict(model_type="qwen3_5", text_config=text)))
    cfg = LoopConfig(core_start=1, core_end=2, num_passes=3, max_passes=3,
                     mode="residual_refine", mixer_rank=2, lora_rank=0, coda_lora_rank=0,
                     grad_checkpoint=False)
    model = LoopedQwen38(base, cfg)
    model.residual_gates = [mx.ones((32,)) for _ in range(2)]
    model.eval()
    return model


def test_author_and_trajectory_paths(tmp_path):
    model = tiny_model()
    author_ckpt = tmp_path / "author.safetensors"
    model.save_adapters(str(author_ckpt))
    model.load_adapters(str(author_ckpt), strict=True)
    ids = mx.array([[2, 7, 11, 9, 1]])
    reference = [model(ids, num_passes=t) for t in (1, 2, 3)]
    mx.eval(reference)
    gate = attach_pass_trajectory(model)
    assert set(model.trainable_state()) == {"pass_trajectory.weight"}
    assert mx.array_equal(model(ids), reference[2]).item()
    gate.weight = mx.array([0.4, -0.6, 0.3])
    gate.enabled = False
    assert mx.array_equal(model(ids), reference[2]).item()
    gate.enabled = True
    for i in (0, 1):
        assert mx.array_equal(model(ids, num_passes=i + 1), reference[i]).item()

    adapted = model(ids)
    assert not mx.allclose(adapted, reference[2], atol=1e-6).item()
    assert mx.allclose(adapted, model(ids, cache_prelude=True)).item()
    assert mx.allclose(adapted, model(ids, deep_supervision=True)[-1]).item()
    model.train()
    loss, grads = nn.value_and_grad(model, lambda: model(ids)[0, -1, 0])()
    assert mx.isfinite(loss).item()
    assert mx.max(mx.abs(grads["pass_trajectory"]["weight"])).item() > 0
    model.eval()
    cache = model.make_loop_cache()
    pre = model(ids[:, :-1], cache=cache)
    post = model(ids[:, -1:], cache=cache)
    assert mx.allclose(mx.concatenate([pre, post], axis=1), adapted, atol=1e-4).item()

    path = tmp_path / "trajectory.json"
    gate.save(path)
    gate.weight = mx.zeros((3,))
    load_pass_trajectory(model, path)
    assert mx.array_equal(model(ids), adapted).item()
