"""Independent regression tests added during the repository audit.

Each test here reproduces a defect found by source inspection *before* the
underlying implementation is fixed.  Tests are intentionally focused on the
observable contract rather than implementation details.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import numpyforge as nf
from numpyforge.core.model import Model
from numpyforge.layers.dense import Dense
from numpyforge.losses.classification import CrossEntropy
from numpyforge.losses.regression import MSE
from numpyforge.moe.metrics import load_imbalance
from numpyforge.optimizers import SGD, Adam
from numpyforge.optimizers.base import clip_grad_norm_, compute_grad_norm
from numpyforge.parallel.data_parallel import DataParallelRunner
from numpyforge.profiling.memory import parameter_memory
from numpyforge.profiling.profiler import Profiler


# --------------------------------------------------------------------------
# CrossEntropy
# --------------------------------------------------------------------------
class TestAuditCrossEntropy:
    def test_soft_targets_with_class_weights(self):
        logits = np.array([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]])
        soft = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
        weights = np.array([1.0, 2.0, 4.0])
        loss_fn = CrossEntropy(class_weights=weights)
        value, grad = loss_fn(logits, soft)

        log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        probs = np.exp(log_p)
        per_sample = -np.sum(soft * log_p, axis=1)
        row_w = soft @ weights
        expected_loss = float(np.sum(row_w * per_sample) / row_w.sum())
        expected_grad = (probs - soft) * row_w[:, None] / row_w.sum()
        assert value == pytest.approx(expected_loss)
        assert np.allclose(grad, expected_grad)

    def test_soft_targets_as_list_with_class_weights(self):
        logits = np.array([[1.0, 0.0], [0.0, 1.0]])
        soft = [[0.25, 0.75], [0.5, 0.5]]
        loss_fn = CrossEntropy(class_weights=[1.0, 3.0])
        value, grad = loss_fn(logits, soft)
        assert np.isfinite(value)
        assert grad.shape == logits.shape and np.all(np.isfinite(grad))
        assert np.allclose(grad.sum(axis=1), 0.0)

    @pytest.mark.parametrize("ignore_index", [-100, 2, 7])
    def test_ignore_index_out_of_range_with_class_weights(self, ignore_index):
        logits = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        labels = np.array([0, ignore_index, 1])
        loss_fn = CrossEntropy(class_weights=[1.0, 3.0], ignore_index=ignore_index)
        value, grad = loss_fn(logits, labels)
        ref = CrossEntropy(ignore_index=ignore_index)
        ref_value, _ = ref(logits, labels)
        log_p = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        valid = labels != ignore_index
        safe = np.where(valid, labels, 0)
        per_valid = -log_p[np.arange(3), safe][valid]
        w_valid = np.array([1.0, 3.0])[safe][valid]
        expected_loss = float(np.sum(per_valid * w_valid) / np.sum(w_valid))
        assert value == pytest.approx(expected_loss)
        assert np.all(grad[1] == 0.0)
        assert np.allclose(grad.sum(axis=1), 0.0)
        assert ref_value > 0.0


# --------------------------------------------------------------------------
# Shared parameters / optimizer traversal
# --------------------------------------------------------------------------
class SharedLinearModel(Model):
    def __init__(self, seed=0):
        super().__init__()
        self.a = Dense(2, 2, seed=seed)
        self.b = self.a  # deliberate parameter/module aliasing

    def forward(self, x, training=None):
        return self.a(x, training=training)

    def backward(self, grad):
        return self.a.backward(grad)


class TestAuditSharedParameters:
    def test_named_parameters_deduplicates_shared_parameters(self):
        model = SharedLinearModel()
        names = [name for name, _ in model.named_parameters()]
        assert names == ["a.W", "a.b"]
        assert len(model.state_dict()) == 2

    def test_optimizer_updates_shared_parameter_once(self):
        model = SharedLinearModel()
        w_before = model.a.W.data.copy()
        b_before = model.a.b.data.copy()
        model.a.W.grad[...] = 1.0
        model.a.b.grad[...] = 2.0
        opt = SGD(lr=0.1)
        opt.step(model)
        assert np.allclose(model.a.W.data, w_before - 0.1)
        assert np.allclose(model.a.b.data, b_before - 0.2)
        assert set(opt.state) == {"a.W", "a.b"}

    def test_parameter_memory_does_not_double_count_shared_parameters(self):
        model = SharedLinearModel()
        report = parameter_memory(model)
        expected = model.a.W.size * model.a.W.data.dtype.itemsize
        expected += model.a.b.size * model.a.b.data.dtype.itemsize
        assert report["total_bytes"] == expected

    def test_data_parallel_gradient_not_doubled_for_shared_parameter(self):
        model = SharedLinearModel(seed=1)
        model.compile(optimizer=SGD(lr=0.1), loss=MSE())
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4, 2))
        y = rng.normal(size=(4, 2))

        model.zero_grad()
        out = model.forward(X, training=True)
        _, grad = model.compute_loss(out, y)
        model.backward(grad)
        expected_W = model.a.W.grad.copy()
        expected_b = model.a.b.grad.copy()

        model.zero_grad()
        runner = DataParallelRunner(model, num_workers=2, backend="sequential")
        runner.compute_gradients(X, y)
        assert np.allclose(model.a.W.grad, expected_W, rtol=1e-10, atol=1e-12)
        assert np.allclose(model.a.b.grad, expected_b, rtol=1e-10, atol=1e-12)


# --------------------------------------------------------------------------
# Summary / profiler nested module accounting
# --------------------------------------------------------------------------
class TestAuditSummaryNestedParams:
    def test_summary_row_counts_nested_module_parameters(self):
        block = nf.TransformerBlock(8, 2, mlp_dim=12, dropout=0.0, seed=0)
        model = nf.Sequential([block, Dense(8, 2, seed=1)])
        expected_block = sum(p.size for p in block.parameters())
        assert expected_block > 0
        text = model.summary(input_shape=(4, 8), print_fn=None)
        row = next(line for line in text.splitlines() if "TransformerBlock" in line)
        reported = int(row.rsplit(" ", 1)[-1].replace(",", ""))
        assert reported == expected_block

    def test_profiler_layer_params_counts_nested_module_parameters(self):
        block = nf.TransformerBlock(8, 2, mlp_dim=12, dropout=0.0, seed=0)
        model = nf.Sequential([block])
        x = np.random.default_rng(0).normal(size=(2, 4, 8))
        profiles = Profiler(model).profile_layers(x, repeats=1, warmup=0)
        expected_block = sum(p.size for p in block.parameters())
        assert profiles[0].params == expected_block


# --------------------------------------------------------------------------
# Attention fully masked rows
# --------------------------------------------------------------------------
class TestAuditAttentionMasking:
    def test_fully_masked_query_row_has_zero_attention_weights(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, 3, 8))
        attn = nf.MultiHeadAttention(8, 2, dropout=0.0, seed=0)
        # Query position 0 may not attend to any key; other queries attend all.
        mask = np.ones((1, 1, 3, 3), dtype=bool)
        mask[:, :, 0, :] = False
        out = attn(x, training=False, mask=mask)
        weights = attn._cache[3]
        assert weights.shape == (1, 2, 3, 3)
        assert np.all(weights[:, :, 0, :] == 0.0)
        assert np.all(np.isfinite(weights))
        # Zero attention context -> output is just the output projection bias
        # (initialised to zero here).
        assert np.allclose(out[:, 0, :], 0.0)
        # Row 0 output must not depend on values at other positions when fully
        # masked (out_proj bias is zero).
        x2 = x.copy()
        x2[:, 1:, :] += 10.0
        out2 = attn(x2, training=False, mask=mask)
        assert np.allclose(out2[:, 0, :], out[:, 0, :], atol=1e-12)

    def test_fully_masked_rows_backward_is_finite(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 3, 4))
        attn = nf.MultiHeadAttention(4, 2, dropout=0.0, seed=1)
        mask = np.zeros((2, 1, 3, 3), dtype=bool)
        out = attn(x, training=False, mask=mask)
        assert np.allclose(out, 0.0)
        dx = attn.backward(np.ones_like(out))
        assert dx.shape == x.shape
        assert np.all(np.isfinite(dx))
        for _, p in attn.named_parameters():
            assert np.all(np.isfinite(p.grad))


# --------------------------------------------------------------------------
# Atomic model loading
# --------------------------------------------------------------------------
class TestAuditLoadModelWeightsAtomicity:
    def test_optimizer_mismatch_leaves_model_untouched(self, tmp_path):
        src = nf.Sequential([Dense(2, 2, seed=0)])
        src.compile(optimizer=Adam(lr=0.01), loss=MSE())
        path = tmp_path / "model.npz"
        src.save(str(path), include_optimizer=True)

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=SGD(lr=0.5), loss=MSE())
        before = {k: v.copy() for k, v in dst.state_dict().items()}
        opt_before = dst.optimizer.state_dict()
        with pytest.raises(ValueError, match="optimizer"):
            dst.load(str(path))
        after = dst.state_dict()
        for key in before:
            assert np.array_equal(after[key], before[key]), key
        assert dst.optimizer.lr == 0.5
        assert dst.optimizer.state_dict() == opt_before

    def test_bad_pruning_mask_leaves_model_untouched(self, tmp_path):
        src = nf.Sequential([Dense(2, 2, seed=0)])
        src.compile(optimizer=Adam(lr=0.01), loss=MSE())
        src.prune(0.5)
        good = tmp_path / "pruned.npz"
        src.save(str(good), include_optimizer=True)

        # Rewrite the archive with a corrupt mask shape.
        with np.load(good, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        mask_key = next(k for k in arrays if k.startswith("mask/"))
        arrays[mask_key] = arrays[mask_key].reshape(-1)[:1]
        bad = tmp_path / "bad_mask.npz"
        with open(bad, "wb") as fh:
            np.savez(fh, **arrays)

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=Adam(lr=0.01), loss=MSE())
        before = {k: v.copy() for k, v in dst.state_dict().items()}
        with pytest.raises(ValueError, match="mask"):
            dst.load(str(bad))
        after = dst.state_dict()
        for key in before:
            assert np.array_equal(after[key], before[key]), key


# --------------------------------------------------------------------------
# Pooling validation / dtype
# --------------------------------------------------------------------------
class TestAuditPooling:
    def test_avg_pool_backward_rejects_wrong_shape(self):
        pool = nf.AvgPool2D(pool_size=2)
        x = np.arange(16.0).reshape(1, 4, 4, 1)
        out = pool(x)
        assert out.shape == (1, 2, 2, 1)
        with pytest.raises(ValueError, match="shape"):
            pool.backward(np.ones((1, 1, 1, 1)))

    def test_avg_pool_preserves_float32_dtype(self):
        pool = nf.AvgPool2D(pool_size=2)
        x = np.arange(16.0, dtype=np.float32).reshape(1, 4, 4, 1)
        out = pool(x)
        assert out.dtype == np.float32
        dx = pool.backward(np.ones_like(out))
        assert dx.dtype == np.float32 and dx.shape == x.shape

    def test_global_avg_pool_backward_validation(self):
        layer = nf.GlobalAveragePooling2D()
        with pytest.raises(RuntimeError):
            layer.backward(np.ones((2, 3)))
        x = np.ones((2, 3, 4, 5))
        out = layer(x)
        assert out.shape == (2, 5)
        with pytest.raises(ValueError, match="shape"):
            layer.backward(np.ones((2, 1)))

    def test_global_avg_pool_preserves_float32(self):
        layer = nf.GlobalAveragePooling2D()
        x = np.ones((2, 2, 2, 3), dtype=np.float32)
        out = layer(x)
        dx = layer.backward(np.ones_like(out))
        assert out.dtype == np.float32 and dx.dtype == np.float32


# --------------------------------------------------------------------------
# Gradient norm validation
# --------------------------------------------------------------------------
class TestAuditGradNormValidation:
    @pytest.mark.parametrize("norm_type", [0.0, -1.0, -np.inf, np.nan])
    def test_compute_grad_norm_rejects_invalid_norm_type(self, norm_type):
        p = nf.Parameter(np.array([1.0, 2.0]))
        p.grad[...] = [3.0, 4.0]
        with pytest.raises(ValueError):
            compute_grad_norm([p], norm_type)
        with pytest.raises(ValueError):
            clip_grad_norm_([p], 1.0, norm_type=norm_type)

    def test_compute_grad_norm_rejects_bool_and_non_numeric(self):
        p = nf.Parameter(np.array([1.0, 2.0]))
        p.grad[...] = [3.0, 4.0]
        with pytest.raises(TypeError):
            compute_grad_norm([p], True)
        with pytest.raises(TypeError):
            compute_grad_norm([p], "two")

    def test_clip_grad_norm_accepts_inf_and_fractional_norm(self):
        p = nf.Parameter(np.array([1.0, 2.0]))
        p.grad[...] = [3.0, 4.0]
        assert compute_grad_norm([p], np.inf) == pytest.approx(4.0)
        assert compute_grad_norm([p], 0.5) == pytest.approx((np.sqrt(3.0) + 2.0) ** 2)
        assert clip_grad_norm_([p], 1.0, norm_type=np.inf) == pytest.approx(4.0)
        assert np.max(np.abs(p.grad)) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Data splitting
# --------------------------------------------------------------------------
class TestAuditStratifiedSplit:
    def test_stratified_split_with_validation_uses_independent_quotas(self):
        X = np.arange(3)
        y = np.array([0, 1, 2])
        split = nf.train_test_split(
            X, y, test_size=1, val_size=1, stratify=y, shuffle=True, seed=0
        )
        X_train, X_val, X_test, y_train, y_val, y_test = split
        assert len(X_train) == len(y_train) == 1
        assert len(X_val) == len(y_val) == 1
        assert len(X_test) == len(y_test) == 1
        all_indices = np.concatenate([X_train, X_val, X_test])
        assert sorted(all_indices.tolist()) == [0, 1, 2]
        assert sorted(np.concatenate([y_train, y_val, y_test]).tolist()) == [0, 1, 2]

    def test_stratified_split_validation_preserves_proportions(self):
        rng = np.random.default_rng(0)
        y = np.array([0] * 10 + [1] * 30)
        X = rng.normal(size=(40, 2))
        splits = nf.train_test_split(
            X, y, test_size=0.25, val_size=0.25, stratify=y, shuffle=True, seed=1
        )
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        assert (len(X_train), len(X_val), len(X_test)) == (20, 10, 10)
        assert len(np.unique(np.vstack([X_train, X_val, X_test]), axis=0)) == 40


# --------------------------------------------------------------------------
# Training checkpoint atomicity
# --------------------------------------------------------------------------
class TestAuditCheckpointAtomicity:
    def _trained_checkpoint(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        X = np.random.default_rng(0).normal(size=(4, 2))
        y = np.random.default_rng(1).normal(size=(4, 2))
        model.fit(X, y, epochs=2, batch_size=2, verbose=0, seed=0)
        ckpt = tmp_path / "ckpt.npz"
        sched = nf.StepLR(model.optimizer, step_size=1, gamma=0.9)
        nf.save_training_checkpoint(
            ckpt, model, optimizer=model.optimizer, scheduler=sched, epoch=2
        )
        return model, ckpt

    def test_checkpoint_optimizer_mismatch_leaves_model_untouched(self, tmp_path):
        _, ckpt = self._trained_checkpoint(tmp_path)
        dst = nf.Sequential([Dense(2, 2, seed=9)])
        dst.compile(optimizer=SGD(lr=0.25), loss=MSE())
        before = {k: v.copy() for k, v in dst.state_dict().items()}
        with pytest.raises(ValueError, match="optimizer"):
            nf.load_training_checkpoint(ckpt, dst)
        for k, v in dst.state_dict().items():
            assert np.array_equal(v, before[k]), k

    def test_checkpoint_scheduler_mismatch_leaves_model_untouched(self, tmp_path):
        _, ckpt = self._trained_checkpoint(tmp_path)
        dst = nf.Sequential([Dense(2, 2, seed=9)])
        dst.compile(optimizer=Adam(lr=0.01), loss=MSE())
        sched = nf.ExponentialLR(dst.optimizer, gamma=0.5)
        before = {k: v.copy() for k, v in dst.state_dict().items()}
        with pytest.raises(ValueError, match="scheduler"):
            nf.load_training_checkpoint(ckpt, dst, scheduler=sched)
        for k, v in dst.state_dict().items():
            assert np.array_equal(v, before[k]), k


# --------------------------------------------------------------------------
# Optimizer state validation / loader atomicity
# --------------------------------------------------------------------------
def _rewrite_archive(src, dst, mutate_meta=None, mutate_arrays=None):
    with np.load(src, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if mutate_meta is not None:
        meta = json.loads(str(arrays["__meta__"][()]))
        mutate_meta(meta)
        arrays["__meta__"] = np.array(json.dumps(meta))
    if mutate_arrays is not None:
        mutate_arrays(arrays)
    with open(dst, "wb") as fh:
        np.savez(fh, **arrays)
    return dst


def _snapshot_optimizer(opt):
    snapshot = {"lr": opt.lr, "weight_decay": opt.weight_decay, "state": {}}
    for name, st in opt.state.items():
        snapshot["state"][name] = {
            k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()
        }
    return snapshot


def _assert_optimizer_equal(opt, snapshot):
    assert opt.lr == snapshot["lr"]
    assert opt.weight_decay == snapshot["weight_decay"]
    assert set(opt.state) == set(snapshot["state"])
    for name, expected in snapshot["state"].items():
        assert set(opt.state[name]) == set(expected)
        for key, value in expected.items():
            actual = opt.state[name][key]
            if isinstance(value, np.ndarray):
                assert np.array_equal(actual, value), (name, key)
            else:
                assert actual == value, (name, key)


class TestAuditOptimizerStateValidation:
    @pytest.mark.parametrize("lr", [-0.1, np.nan, np.inf])
    def test_load_state_dict_rejects_invalid_lr_atomically(self, lr):
        p = nf.Parameter(np.array([1.0]), name="p")
        p.grad[:] = 1.0
        opt = Adam(lr=0.05, weight_decay=0.02)
        opt.step(p)
        before = _snapshot_optimizer(opt)
        with pytest.raises(ValueError):
            opt.load_state_dict({"lr": lr, "weight_decay": 0.02, "state": {"p": {"step": 3}}})
        _assert_optimizer_equal(opt, before)

    @pytest.mark.parametrize("wd", [-1.0, np.nan, np.inf])
    def test_load_state_dict_rejects_invalid_weight_decay_atomically(self, wd):
        opt = Adam(lr=0.05, weight_decay=0.02)
        before = _snapshot_optimizer(opt)
        with pytest.raises(ValueError):
            opt.load_state_dict({"lr": 0.05, "weight_decay": wd, "state": {}})
        _assert_optimizer_equal(opt, before)

    def test_load_state_dict_rejects_malformed_structure_atomically(self):
        p = nf.Parameter(np.array([1.0]), name="p")
        p.grad[:] = 1.0
        opt = Adam(lr=0.05)
        opt.step(p)
        before = _snapshot_optimizer(opt)
        bad_states = [
            {"lr": "oops", "state": {}},
            {"lr": 0.1, "state": []},
            {"lr": 0.1, "state": {"p": "not-a-dict"}},
            {"lr": 0.1, "state": {"p": {"exp_avg": "bad"}}},
            {"lr": 0.1, "state": {"p": {"step": True}}},
            {"lr": 0.1, "state": {1: {"step": 1}}},
        ]
        for bad in bad_states:
            with pytest.raises((TypeError, ValueError)):
                opt.load_state_dict(bad)
            _assert_optimizer_equal(opt, before)


class TestAuditModelLoaderOptimizerAtomicity:
    def _make_source(self, tmp_path):
        src = nf.Sequential([Dense(2, 2, seed=0)])
        src.compile(optimizer=Adam(lr=0.01, weight_decay=0.01), loss=MSE())
        src.train_step(np.ones((2, 2)), np.zeros((2, 2)))
        path = tmp_path / "src.npz"
        src.save(str(path), include_optimizer=True)
        return src, path

    def _make_dest(self):
        dst = nf.Sequential([Dense(2, 2, seed=7)])
        dst.compile(optimizer=Adam(lr=0.123, weight_decay=0.5), loss=MSE())
        dst.train_step(np.full((2, 2), 2.0), np.ones((2, 2)))
        return dst

    def _assert_load_fails_atomically(self, dst, path):
        weights = {k: v.copy() for k, v in dst.state_dict().items()}
        opt_before = _snapshot_optimizer(dst.optimizer)
        with pytest.raises((TypeError, ValueError)):
            dst.load(str(path))
        for key, value in dst.state_dict().items():
            assert np.array_equal(value, weights[key]), key
        _assert_optimizer_equal(dst.optimizer, opt_before)

    @pytest.mark.parametrize("bad_lr", ["not-a-number", -0.5, np.nan])
    def test_invalid_optimizer_config_lr_does_not_mutate_model(self, tmp_path, bad_lr):
        _, path = self._make_source(tmp_path)
        dst = self._make_dest()
        bad = _rewrite_archive(
            path,
            tmp_path / "bad_lr.npz",
            mutate_meta=lambda m: m["optimizer"]["config"].__setitem__("lr", bad_lr),
        )
        self._assert_load_fails_atomically(dst, bad)

    def test_mismatched_optimizer_state_shape_does_not_mutate_model(self, tmp_path):
        _, path = self._make_source(tmp_path)
        dst = self._make_dest()

        def corrupt(arrays):
            key = next(k for k in arrays if k.startswith("opt/") and k.endswith("/exp_avg"))
            arrays[key] = np.ones((1, 1))

        bad = _rewrite_archive(path, tmp_path / "bad_shape.npz", mutate_arrays=corrupt)
        self._assert_load_fails_atomically(dst, bad)

    def test_unknown_optimizer_state_parameter_does_not_mutate_model(self, tmp_path):
        _, path = self._make_source(tmp_path)
        dst = self._make_dest()

        def corrupt(arrays):
            key = next(k for k in arrays if k.startswith("opt/") and k.endswith("/exp_avg"))
            arrays[key.replace("layers.0.W", "layers.0.ghost")] = arrays.pop(key)

        bad = _rewrite_archive(path, tmp_path / "ghost.npz", mutate_arrays=corrupt)
        self._assert_load_fails_atomically(dst, bad)

    def test_malformed_optimizer_state_scalar_does_not_mutate_model(self, tmp_path):
        _, path = self._make_source(tmp_path)
        dst = self._make_dest()

        def corrupt(arrays):
            key = next(k for k in arrays if k.startswith("opt/") and k.endswith("/step"))
            arrays[key] = np.array("not-a-step")

        bad = _rewrite_archive(path, tmp_path / "bad_scalar.npz", mutate_arrays=corrupt)
        self._assert_load_fails_atomically(dst, bad)


class TestAuditCheckpointMetadataAtomicity:
    def _checkpoint(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=Adam(lr=0.01), loss=MSE())
        model.fit(
            np.random.default_rng(0).normal(size=(4, 2)),
            np.random.default_rng(1).normal(size=(4, 2)),
            epochs=1,
            batch_size=2,
            verbose=0,
            seed=0,
        )
        ckpt = tmp_path / "ckpt.npz"
        sched = nf.StepLR(model.optimizer, step_size=1, gamma=0.9)
        nf.save_training_checkpoint(ckpt, model, optimizer=model.optimizer, scheduler=sched, epoch=1)
        return ckpt

    def _dest(self):
        dst = nf.Sequential([Dense(2, 2, seed=9)])
        dst.compile(optimizer=Adam(lr=0.01), loss=MSE())
        return dst

    def _assert_failed_load_atomic(self, dst, path, **kwargs):
        weights = {k: v.copy() for k, v in dst.state_dict().items()}
        opt_before = _snapshot_optimizer(dst.optimizer)
        with pytest.raises((TypeError, ValueError, KeyError)):
            nf.load_training_checkpoint(path, dst, **kwargs)
        for key, value in dst.state_dict().items():
            assert np.array_equal(value, weights[key]), key
        _assert_optimizer_equal(dst.optimizer, opt_before)

    def test_malformed_callback_entry_leaves_model_untouched(self, tmp_path):
        src = self._checkpoint(tmp_path)
        bad = _rewrite_archive(
            src,
            tmp_path / "bad_cb.npz",
            mutate_meta=lambda m: m.__setitem__("callbacks", ["not-a-dict"]),
        )
        self._assert_failed_load_atomic(
            self._dest(), bad, callbacks=[nf.EarlyStopping()]
        )

    def test_callback_missing_state_leaves_model_untouched(self, tmp_path):
        src = self._checkpoint(tmp_path)
        bad = _rewrite_archive(
            src,
            tmp_path / "bad_cb2.npz",
            mutate_meta=lambda m: m.__setitem__(
                "callbacks", [{"index": 0, "type": "EarlyStopping"}]
            ),
        )
        self._assert_failed_load_atomic(
            self._dest(), bad, callbacks=[nf.EarlyStopping()]
        )

    def test_malformed_scheduler_state_leaves_model_untouched(self, tmp_path):
        src = self._checkpoint(tmp_path)
        bad = _rewrite_archive(
            src,
            tmp_path / "bad_sched.npz",
            mutate_meta=lambda m: m.__setitem__("scheduler", "not-a-dict"),
        )
        dst = self._dest()
        sched = nf.StepLR(dst.optimizer, step_size=1, gamma=0.9)
        self._assert_failed_load_atomic(dst, bad, scheduler=sched)

    def test_malformed_epoch_leaves_model_untouched(self, tmp_path):
        src = self._checkpoint(tmp_path)
        bad = _rewrite_archive(
            src,
            tmp_path / "bad_epoch.npz",
            mutate_meta=lambda m: m.__setitem__("epoch", "not-an-int"),
        )
        self._assert_failed_load_atomic(self._dest(), bad)

    def test_malformed_rng_state_leaves_model_untouched(self, tmp_path):
        src = self._checkpoint(tmp_path)
        bad = _rewrite_archive(
            src,
            tmp_path / "bad_rng.npz",
            mutate_meta=lambda m: m.__setitem__("rng_state", {"not": "a-state"}),
        )
        rng = np.random.default_rng(123)
        rng_before = rng.bit_generator.state
        dst = self._dest()
        self._assert_failed_load_atomic(dst, bad, rng=rng)
        assert rng.bit_generator.state == rng_before

    def test_empty_optimizer_state_still_restores_config_and_checks_type(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=Adam(lr=0.07, weight_decay=0.02), loss=MSE())
        ckpt = tmp_path / "fresh.npz"
        nf.save_training_checkpoint(ckpt, model, optimizer=model.optimizer, epoch=0)

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=Adam(lr=0.9, weight_decay=0.5), loss=MSE())
        nf.load_training_checkpoint(ckpt, dst)
        assert dst.optimizer.lr == pytest.approx(0.07)
        assert dst.optimizer.weight_decay == pytest.approx(0.02)
        assert dst.optimizer.state == {}

        wrong = nf.Sequential([Dense(2, 2, seed=2)])
        wrong.compile(optimizer=SGD(lr=0.3), loss=MSE())
        before = {k: v.copy() for k, v in wrong.state_dict().items()}
        with pytest.raises(ValueError, match="optimizer"):
            nf.load_training_checkpoint(ckpt, wrong)
        for key, value in wrong.state_dict().items():
            assert np.array_equal(value, before[key]), key


# --------------------------------------------------------------------------
# Metrics / splits / preprocessing / augmentation validation
# --------------------------------------------------------------------------
class TestAuditMetricsAndSplits:
    def test_compute_metrics_three_duplicates_keep_all_values(self, tmp_path):
        y_true = np.array([0, 1, 2, 1])
        y_pred = np.array([0, 2, 2, 1])
        metrics = [nf.Accuracy(), nf.Accuracy(), nf.Accuracy()]
        result = nf.compute_metrics(y_true, y_pred, metrics=metrics)
        assert sorted(result) == ["accuracy", "accuracy_2", "accuracy_3"]
        assert all(v == pytest.approx(0.75) for v in result.values())

    def test_train_test_split_rejects_zero_dimensional_arrays(self):
        with pytest.raises(ValueError, match="dimension|1-D|first"):
            nf.train_test_split(np.array(5.0), test_size=0.2)
        with pytest.raises(ValueError, match="dimension|1-D|first"):
            nf.train_test_split(np.arange(5), np.array(3.0), test_size=0.2)

    def test_array_dataset_unlabelled_split_honours_stratify(self):
        X = np.arange(20).reshape(20, 1)
        labels = np.array([0] * 10 + [1] * 10)
        ds = nf.ArrayDataset(X)
        train, val, test = ds.split(
            test_size=0.25, val_size=0.25, stratify=labels, shuffle=True, seed=1
        )
        # Indices 0-9 carry label 0 and 10-19 carry label 1.
        def counts(split):
            idx = split.X[:, 0]
            return int(np.sum(idx < 10)), int(np.sum(idx >= 10))

        assert counts(train) == (5, 5)
        assert counts(val) == (2, 3)
        assert counts(test) == (3, 2)
        all_idx = np.sort(np.concatenate([train.X[:, 0], val.X[:, 0], test.X[:, 0]]))
        assert np.array_equal(all_idx, np.arange(20))

    def test_onehot_transform_rejects_non_integer_labels(self):
        enc = nf.OneHotEncoder().fit(np.array([0, 1, 2]))
        with pytest.raises((TypeError, ValueError)):
            enc.transform(np.array([0.5, 1.0]))
        with pytest.raises((TypeError, ValueError)):
            enc.transform(np.array([0.0, 1.0]))
        label_enc = nf.LabelEncoder().fit(np.array(["a", "b"]))
        with pytest.raises((TypeError, ValueError)):
            label_enc.inverse_transform(np.array([0.5]))
        with pytest.raises((TypeError, ValueError)):
            label_enc.inverse_transform(np.array([1.0]))
        assert label_enc.inverse_transform(np.array([0, 1])).tolist() == ["a", "b"]

    def test_standard_scaler_state_dict_validation(self):
        scaler = nf.StandardScaler()
        with pytest.raises(RuntimeError):
            scaler.state_dict()
        with pytest.raises((TypeError, ValueError)):
            scaler.load_state_dict({"mean": [0.0, 1.0]})
        with pytest.raises((TypeError, ValueError)):
            scaler.load_state_dict(
                {"mean": np.zeros(2), "scale": np.ones(3)}
            )
        scaler.fit(np.array([[0.0, 1.0], [2.0, 3.0]]))
        state = scaler.state_dict()
        restored = nf.StandardScaler().load_state_dict(state)
        np.testing.assert_allclose(
            restored.transform(np.array([[1.0, 2.0]])),
            scaler.transform(np.array([[1.0, 2.0]])),
        )

    def test_augment_batch_validates_and_converts_even_when_disabled(self):
        with pytest.raises(ValueError):
            nf.augment_batch(np.ones((2, 3)))
        with pytest.raises(ValueError):
            nf.augment_batch(np.ones((1, 2, 2, 1)), horizontal_flip=-0.1)
        with pytest.raises(ValueError):
            nf.augment_batch(np.ones((1, 2, 2, 1)), max_shift=-1)
        with pytest.raises(ValueError):
            nf.augment_batch(np.ones((1, 2, 2, 1)), noise_std=-0.1)
        images = np.arange(4, dtype=np.int64).reshape(1, 2, 2, 1)
        out = nf.augment_batch(images)
        assert out.dtype == np.float64
        assert not np.shares_memory(out, images)

    def test_mixup_rejects_zero_dimensional_targets(self):
        with pytest.raises((TypeError, ValueError)):
            nf.mixup(np.ones((2, 3)), np.array(1), alpha=0.2, seed=0)


class TestAuditTrainingAndCompileValidation:
    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_model_compile_rejects_nonfinite_regularization(self, value):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        with pytest.raises(ValueError):
            model.compile(optimizer=Adam(), loss=MSE(), l1=value)
        assert model.loss_fn is None and model.optimizer is None
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError):
            model.compile(optimizer=Adam(), loss=MSE(), l2=value)
        assert model.l2 == 0.0

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_regularizers_reject_nonfinite_strength(self, value):
        with pytest.raises(ValueError):
            nf.L1Regularizer(value)
        with pytest.raises(ValueError):
            nf.L2Regularizer(value)

    @pytest.mark.parametrize("kwargs", [{"clip_norm": np.nan}, {"clip_norm": np.inf}, {"clip_value": np.nan}, {"clip_value": np.inf}])
    def test_trainer_rejects_nonfinite_clipping(self, kwargs):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=Adam(), loss=MSE())
        with pytest.raises(ValueError):
            nf.Trainer(model, verbose=0, **kwargs)


# --------------------------------------------------------------------------
# Training checkpoint masks, optimizer/scheduler/callback validation, metrics
# --------------------------------------------------------------------------
class TestAuditTrainingCheckpointAndValidation:
    def test_training_checkpoint_restores_pruning_masks(self, tmp_path):
        model = nf.Sequential([Dense(4, 3, seed=0), Dense(3, 2, seed=1)])
        model.compile(optimizer=Adam(), loss=MSE())
        model.prune(0.5)
        masks = {name: p.mask.copy() for name, p in model.named_parameters() if p.mask is not None}
        assert masks
        path = tmp_path / "pruned_training.npz"
        nf.save_training_checkpoint(path, model)

        target = nf.Sequential([Dense(4, 3, seed=7), Dense(3, 2, seed=8)])
        target.compile(optimizer=Adam(), loss=MSE())
        # Pre-existing mask on a parameter that had none in the archive must be cleared.
        target.layers[1].b.mask = np.zeros(target.layers[1].b.shape, dtype=bool)
        nf.load_training_checkpoint(path, target)
        for name, p in target.named_parameters():
            if name in masks:
                assert p.mask is not None, name
                assert np.array_equal(p.mask, masks[name])
                assert np.all(p.data[~p.mask] == 0.0)
            else:
                assert p.mask is None, name
        # The checkpoint archive includes the stored mask arrays.
        with np.load(path, allow_pickle=False) as archive:
            assert any(k.startswith("mask/") for k in archive.files)

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: nf.Adam(eps=np.nan),
            lambda: nf.Adam(eps=np.inf),
            lambda: nf.RMSProp(eps=np.nan),
            lambda: nf.RMSProp(eps=np.inf),
            lambda: nf.RMSProp(momentum=np.nan),
            lambda: nf.RMSProp(momentum=np.inf),
            lambda: nf.SGD(momentum=np.nan),
            lambda: nf.SGD(momentum=np.inf),
        ],
    )
    def test_optimizer_constructors_reject_nonfinite_hyperparameters(self, factory):
        with pytest.raises(ValueError):
            factory()

    def test_onehot_inverse_transform_before_fit_raises_runtime_error(self):
        with pytest.raises(RuntimeError):
            nf.OneHotEncoder().inverse_transform(np.eye(3))

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: nf.StepLR(SGD(), step_size=2, gamma=np.nan),
            lambda: nf.StepLR(SGD(), step_size=2, gamma=np.inf),
            lambda: nf.ExponentialLR(SGD(), gamma=np.nan),
            lambda: nf.ExponentialLR(SGD(), gamma=np.inf),
            lambda: nf.CosineAnnealingLR(SGD(), T_max=4, eta_min=np.nan),
            lambda: nf.CosineAnnealingLR(SGD(), T_max=4, eta_min=np.inf),
            lambda: nf.ReduceLROnPlateau(SGD(), min_delta=np.nan),
            lambda: nf.ReduceLROnPlateau(SGD(), min_delta=np.inf),
            lambda: nf.ReduceLROnPlateau(SGD(), min_lr=-0.1),
            lambda: nf.ReduceLROnPlateau(SGD(), min_lr=np.nan),
            lambda: nf.ReduceLROnPlateau(SGD(), cooldown=-1),
            lambda: nf.ReduceLROnPlateau(SGD(), cooldown=1.5),
        ],
    )
    def test_scheduler_constructors_reject_invalid_hyperparameters(self, factory):
        with pytest.raises((ValueError, TypeError)):
            factory()

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.0])
    def test_early_stopping_rejects_invalid_min_delta(self, bad):
        with pytest.raises(ValueError):
            nf.EarlyStopping(min_delta=bad)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_early_stopping_rejects_nonfinite_baseline(self, bad):
        with pytest.raises(ValueError):
            nf.EarlyStopping(baseline=bad)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.0])
    def test_checkpoint_callbacks_reject_invalid_min_delta(self, bad, tmp_path):
        with pytest.raises(ValueError):
            nf.ModelCheckpoint(tmp_path / "m.npz", min_delta=bad)
        with pytest.raises(ValueError):
            nf.BestModelCheckpoint(tmp_path / "b.npz", min_delta=bad)

    def test_metric_improved_ignores_nonfinite_values(self):
        from numpyforge.training.callbacks import metric_improved

        assert metric_improved(np.nan, None, "min", 0.0) is False
        assert metric_improved(np.inf, None, "min", 0.0) is False
        assert metric_improved(1.0, None, "min", 0.0) is True
        assert metric_improved(np.nan, 1.0, "min", 0.0) is False
        assert metric_improved(np.nan, 1.0, "max", 0.0) is False
        assert metric_improved(0.5, 1.0, "min", 0.0) is True

    def test_confusion_matrix_rejects_empty_and_non_integer_labels(self):
        with pytest.raises(ValueError):
            nf.confusion_matrix(np.array([], dtype=int), np.array([], dtype=int))
        with pytest.raises((TypeError, ValueError)):
            nf.confusion_matrix(np.array([0.0, 1.5]), np.array([0.0, 1.0]))
        with pytest.raises((TypeError, ValueError)):
            nf.confusion_matrix(np.array([True, False]), np.array([True, False]))
        with pytest.raises(ValueError):
            nf.confusion_matrix(np.array([0, 1]), np.array([0, 1]), num_classes=0)
        # Integral float labels are unambiguous and may be accepted.
        cm = nf.confusion_matrix(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
        assert np.array_equal(cm, [[1, 0], [1, 0]])
        with pytest.raises(ValueError):
            nf.precision_recall_f1(np.array([], dtype=int), np.array([], dtype=int))
        with pytest.raises((TypeError, ValueError)):
            nf.precision_recall_f1(np.array([0.0, 1.5]), np.array([0.0, 1.0]))

    def test_binary_accuracy_rejects_nonfinite_threshold(self):
        with pytest.raises(ValueError):
            nf.BinaryAccuracy(threshold=np.nan)
        with pytest.raises(ValueError):
            nf.BinaryAccuracy(threshold=np.inf)

    def test_metrics_reject_empty_inputs(self):
        empty = np.array([], dtype=np.float64)
        for metric in (
            nf.Accuracy(),
            nf.BinaryAccuracy(),
            nf.MeanSquaredError(),
            nf.MeanAbsoluteError(),
            nf.R2Score(),
        ):
            with pytest.raises(ValueError):
                metric(empty, empty)

    def test_quantization_and_pruning_bool_validation(self):
        model = nf.Sequential([Dense(3, 2, seed=0)])
        with pytest.raises(TypeError):
            nf.estimate_quantized_size(model, per_channel=1)
        with pytest.raises(TypeError):
            nf.quantize_model(model, symmetric=1)
        with pytest.raises(TypeError):
            nf.estimate_quantized_size(model, symmetric=1)
        with pytest.raises(TypeError):
            nf.apply_pruning(model, 0.5, include_bias=1)
        assert all(p.mask is None for _, p in model.named_parameters())
        with pytest.raises(TypeError):
            nf.apply_pruning(model, 0.5, accumulate=1)
        assert all(p.mask is None for _, p in model.named_parameters())


# --------------------------------------------------------------------------
# MoE routing statistics / router validation
# --------------------------------------------------------------------------
class TestAuditMoERoutingStats:
    def test_routing_statistics_imbalance_counts_unused_high_experts(self):
        probs = np.array([[0.7, 0.2, 0.1, 0.0], [0.6, 0.3, 0.1, 0.0]])
        idx = np.argmax(probs, axis=1, keepdims=True)
        stats = nf.routing_statistics(probs, idx)
        assert stats["utilization"] == pytest.approx(0.25)
        # All four experts must be included in the count variation even though
        # only expert 0 was selected.
        assert stats["imbalance"] == pytest.approx(load_imbalance(probs=probs, topk_indices=idx))
        expected = np.std([2.0, 0.0, 0.0, 0.0]) / np.mean([2.0, 0.0, 0.0, 0.0])
        assert stats["imbalance"] == pytest.approx(expected)
        assert stats["imbalance"] > 0.0

    def test_router_compute_logits_rejects_zero_dimensional_input(self):
        router = nf.Router(3, 4, seed=0)
        with pytest.raises(ValueError):
            router.compute_logits(np.array(1.0))


# --------------------------------------------------------------------------
# Optimizer / preprocessing constructor validation
# --------------------------------------------------------------------------
class TestAuditConstructorValidation:
    @pytest.mark.parametrize(
        "factory",
        [
            lambda: nf.Adam(betas=(0.9, 0.999, 0.5)),
            lambda: nf.Adam(betas=(0.9,)),
            lambda: nf.Adam(betas=(True, 0.999)),
            lambda: nf.Adam(eps=True),
            lambda: nf.Adam(lr=True),
            lambda: nf.Adam(weight_decay=False),
            lambda: nf.AdamW(eps=True),
            lambda: nf.RMSProp(eps=True),
            lambda: nf.RMSProp(alpha=True),
            lambda: nf.SGD(momentum=True),
            lambda: nf.SGD(dampening=True),
            lambda: nf.SGD(lr=True),
        ],
    )
    def test_optimizer_constructor_rejects_invalid_numeric_hyperparameters(self, factory):
        with pytest.raises((TypeError, ValueError)):
            factory()

    @pytest.mark.parametrize(
        "feature_range",
        [
            (np.nan, 1.0),
            (0.0, np.inf),
            (-np.inf, 1.0),
            (0.0, 1.0, 2.0),
            (True, 2.0),
            ("0", "1"),
            (0.0, 1.0),
            1.0,
            None,
        ],
    )
    def test_minmax_scaler_validates_feature_range(self, feature_range):
        if feature_range == (0.0, 1.0):
            assert nf.MinMaxScaler(feature_range).feature_range == (0.0, 1.0)
            return
        with pytest.raises((TypeError, ValueError)):
            nf.MinMaxScaler(feature_range)

    def test_onehot_and_class_weights_reject_bool_or_fractional_num_classes(self):
        with pytest.raises((TypeError, ValueError)):
            nf.OneHotEncoder(num_classes=True)
        with pytest.raises((TypeError, ValueError)):
            nf.compute_class_weights(np.array([0, 1]), num_classes=True)
        with pytest.raises((TypeError, ValueError)):
            nf.compute_class_weights(np.array([0, 1]), num_classes=2.5)


# --------------------------------------------------------------------------
# Optimizer hyperparameter persistence / saving mismatched optimizer
# --------------------------------------------------------------------------
class TestAuditOptimizerConfigPersistence:
    @pytest.mark.parametrize(
        "optimizer",
        [
            nf.SGD(lr=0.2, momentum=0.7, weight_decay=0.03, dampening=0.1),
            nf.RMSProp(
                lr=0.03,
                alpha=0.8,
                eps=1e-6,
                weight_decay=0.02,
                momentum=0.4,
                centered=True,
            ),
            nf.Adam(lr=0.02, betas=(0.8, 0.9), eps=2e-6, weight_decay=0.03, amsgrad=True),
            nf.AdamW(lr=0.02, betas=(0.85, 0.95), eps=3e-6, weight_decay=0.04),
        ],
    )
    def test_load_model_weights_restores_optimizer_config(self, tmp_path, optimizer):
        src = nf.Sequential([Dense(2, 2, seed=0)])
        src.compile(optimizer=optimizer, loss=MSE())
        src.train_step(np.ones((2, 2)), np.zeros((2, 2)))
        path = tmp_path / "model.npz"
        src.save(str(path), include_optimizer=True)

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=type(optimizer)(), loss=MSE())
        nf.load_model_weights(dst, path)
        assert dst.optimizer.get_config() == src.optimizer.get_config()
        assert set(dst.optimizer.state) == set(src.optimizer.state)

    def test_load_model_weights_rejects_invalid_full_optimizer_config_atomically(self, tmp_path):
        src = nf.Sequential([Dense(2, 2, seed=0)])
        src.compile(optimizer=nf.Adam(lr=0.01, betas=(0.8, 0.9)), loss=MSE())
        src.train_step(np.ones((2, 2)), np.zeros((2, 2)))
        path = tmp_path / "model.npz"
        src.save(str(path), include_optimizer=True)
        bad = _rewrite_archive(
            path,
            tmp_path / "bad.npz",
            mutate_meta=lambda m: m["optimizer"]["config"].__setitem__("betas", [0.8]),
        )

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=nf.Adam(lr=0.5, betas=(0.6, 0.7)), loss=MSE())
        before = {k: v.copy() for k, v in dst.state_dict().items()}
        opt_before = _snapshot_optimizer(dst.optimizer)
        with pytest.raises(ValueError):
            nf.load_model_weights(dst, bad)
        for key, value in dst.state_dict().items():
            assert np.array_equal(value, before[key]), key
        _assert_optimizer_equal(dst.optimizer, opt_before)

    def test_training_checkpoint_restores_full_optimizer_config(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(
            optimizer=nf.Adam(lr=0.02, betas=(0.8, 0.9), eps=2e-6, weight_decay=0.03, amsgrad=True),
            loss=MSE(),
        )
        path = tmp_path / "ckpt.npz"
        nf.save_training_checkpoint(path, model, optimizer=model.optimizer, epoch=0)

        dst = nf.Sequential([Dense(2, 2, seed=1)])
        dst.compile(optimizer=nf.Adam(lr=0.5), loss=MSE())
        nf.load_training_checkpoint(path, dst)
        assert dst.optimizer.get_config() == model.optimizer.get_config()

    def test_training_checkpoint_saves_the_optimizer_argument_metadata(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=nf.Adam(lr=0.01), loss=MSE())
        sgd = nf.SGD(lr=0.3, momentum=0.9)
        path = tmp_path / "ckpt.npz"
        nf.save_training_checkpoint(path, model, optimizer=sgd, epoch=0)

        adam_dst = nf.Sequential([Dense(2, 2, seed=1)])
        adam_dst.compile(optimizer=nf.Adam(lr=0.01), loss=MSE())
        with pytest.raises(ValueError, match="optimizer"):
            nf.load_training_checkpoint(path, adam_dst)

        sgd_dst = nf.Sequential([Dense(2, 2, seed=2)])
        sgd_dst.compile(optimizer=nf.SGD(lr=0.5), loss=MSE())
        nf.load_training_checkpoint(path, sgd_dst)
        assert sgd_dst.optimizer.get_config() == sgd.get_config()


# --------------------------------------------------------------------------
# Scheduler state-dict safety
# --------------------------------------------------------------------------
class TestAuditSchedulerStateSafety:
    def test_load_state_dict_does_not_overwrite_optimizer(self):
        opt = SGD(lr=0.5)
        sched = nf.StepLR(opt, step_size=2, gamma=0.1)
        sched.load_state_dict(
            {"scheduler": "StepLR", "last_epoch": 3, "optimizer": {"lr": 123.0}}
        )
        assert sched.optimizer is opt
        assert sched.last_epoch == 3

    @pytest.mark.parametrize(
        "state",
        [
            {"scheduler": "StepLR", "last_epoch": "x"},
            {"scheduler": "StepLR", "last_epoch": True},
            {"scheduler": "StepLR", "last_epoch": -1},
            {"scheduler": "StepLR", "step_size": 1.5},
            {"scheduler": "StepLR", "step_size": 0},
            {"scheduler": "StepLR", "gamma": 0.0},
            {"scheduler": "StepLR", "gamma": float("nan")},
            {"scheduler": "Wrong"},
            ["not", "a", "dict"],
        ],
    )
    def test_load_state_dict_rejects_malformed(self, state):
        sched = nf.StepLR(SGD(lr=0.5), step_size=2, gamma=0.1)
        before = sched.last_epoch
        with pytest.raises(ValueError):
            sched.load_state_dict(state)
        assert sched.last_epoch == before

    def test_unknown_legacy_keys_are_ignored(self):
        sched = nf.StepLR(SGD(lr=0.5), step_size=2, gamma=0.1)
        sched.load_state_dict({"scheduler": "StepLR", "last_epoch": 5, "nonsense": 1})
        assert sched.last_epoch == 5

    def test_reduce_on_plateau_state_type_validation(self):
        sched = nf.ReduceLROnPlateau(SGD(lr=1.0))
        with pytest.raises(ValueError):
            sched.load_state_dict({"scheduler": "ReduceLROnPlateau", "factor": 1.5})
        with pytest.raises(ValueError):
            sched.load_state_dict({"scheduler": "ReduceLROnPlateau", "mode": "sideways"})
        with pytest.raises(ValueError):
            sched.load_state_dict({"scheduler": "ReduceLROnPlateau", "min_lr": -1.0})


# --------------------------------------------------------------------------
# Loss / regularizer numeric validation
# --------------------------------------------------------------------------
class TestAuditLossNumericValidation:
    @pytest.mark.parametrize("bad", [True, False, "1.5", object()])
    def test_huber_rejects_non_numeric_delta(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.Huber(bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
    def test_huber_rejects_invalid_delta(self, bad):
        with pytest.raises(ValueError):
            nf.Huber(bad)

    @pytest.mark.parametrize("cls", [nf.L1Regularizer, nf.L2Regularizer])
    @pytest.mark.parametrize("bad", [True, "0.1", float("nan"), -1.0])
    def test_regularizers_reject_invalid_strength(self, cls, bad):
        with pytest.raises((TypeError, ValueError)):
            cls(bad)

    def test_penalty_helpers_reject_invalid_strength(self):
        p = nf.core.parameter.Parameter(np.ones(3))
        with pytest.raises((TypeError, ValueError)):
            nf.l1_penalty(p, "0.1")
        with pytest.raises((TypeError, ValueError)):
            nf.l2_penalty(p, float("nan"))

    @pytest.mark.parametrize("bad", [True, "0.1", float("nan")])
    def test_compile_rejects_invalid_l1_l2(self, bad):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        with pytest.raises((TypeError, ValueError)):
            model.compile(optimizer=SGD(), loss=MSE(), l1=bad)
        with pytest.raises((TypeError, ValueError)):
            model.compile(optimizer=SGD(), loss=MSE(), l2=bad)


# --------------------------------------------------------------------------
# Layer constructor validation
# --------------------------------------------------------------------------
class TestAuditLayerValidation:
    @pytest.mark.parametrize("bad", [True, "0.1", float("nan")])
    def test_leaky_relu_rejects_invalid_alpha(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.LeakyReLU(bad)

    @pytest.mark.parametrize("bad", [True, "0.9"])
    def test_batchnorm_rejects_bool_or_str_momentum(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.BatchNorm(3, momentum=bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0, True])
    def test_batchnorm_rejects_invalid_eps(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.BatchNorm(3, eps=bad)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, True])
    def test_layernorm_rejects_invalid_eps(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.LayerNorm(3, eps=bad)

    def test_layernorm_rejects_bool_normalized_shape(self):
        with pytest.raises(TypeError):
            nf.LayerNorm(True)

    def test_batchnorm_and_layernorm_reject_empty_inputs(self):
        with pytest.raises(ValueError):
            nf.BatchNorm(3)(np.zeros((0, 3)))
        with pytest.raises(ValueError):
            nf.LayerNorm(3)(np.zeros((0, 3)))

    @pytest.mark.parametrize("bad", [True, "0.5", float("nan")])
    def test_dense_rejects_invalid_gain(self, bad):
        with pytest.raises((TypeError, ValueError)):
            Dense(2, 3, gain=bad)

    @pytest.mark.parametrize("bad", [(2.9, 2), (True, 2), (2, False)])
    def test_conv2d_rejects_non_integer_kernel_pair(self, bad):
        with pytest.raises(TypeError):
            nf.Conv2D(1, 2, kernel_size=bad)

    @pytest.mark.parametrize("bad", [(2.9, 2), (True, 2)])
    def test_pooling_rejects_non_integer_pair(self, bad):
        with pytest.raises(TypeError):
            nf.MaxPool2D(pool_size=bad)
        with pytest.raises(TypeError):
            nf.AvgPool2D(pool_size=bad)

    @pytest.mark.parametrize("bad", [float("nan"), 1.5, -0.1])
    def test_residual_mlp_block_rejects_invalid_dropout(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.ResidualMLPBlock(4, dropout=bad)

    def test_residual_mlp_block_rejects_zero_hidden_dim(self):
        with pytest.raises(ValueError):
            nf.ResidualMLPBlock(4, hidden_dim=0)

    def test_transformer_block_rejects_zero_mlp_dim(self):
        with pytest.raises(ValueError):
            nf.TransformerBlock(4, 2, mlp_dim=0)


# --------------------------------------------------------------------------
# MoE validation
# --------------------------------------------------------------------------
class TestAuditMoEValidation:
    def test_moe_layer_rejects_invalid_numeric_options(self):
        with pytest.raises((TypeError, ValueError)):
            nf.MoELayer(4, num_experts=2, dropout="0.1")
        with pytest.raises((TypeError, ValueError)):
            nf.MoELayer(4, num_experts=2, aux_loss_weight=True)
        with pytest.raises((TypeError, ValueError)):
            nf.MoELayer(4, num_experts=2, aux_loss_weight=float("nan"))
        with pytest.raises((TypeError, ValueError)):
            nf.MoELayer(4, num_experts=2, router_temperature=0)
        with pytest.raises((TypeError, ValueError)):
            nf.MoELayer(4, num_experts=2, router_temperature=float("inf"))

    def test_load_balancing_rejects_row_mismatch_and_empty(self):
        probs = np.full((2, 3), 0.3)
        with pytest.raises(ValueError):
            nf.load_balancing_loss(probs, np.zeros((3, 1), dtype=int), num_experts=3)
        with pytest.raises(ValueError):
            nf.load_balancing_grad(probs, np.zeros((3, 1), dtype=int), num_experts=3)
        with pytest.raises(ValueError):
            nf.load_balancing_loss(np.zeros((0, 3)), np.zeros((0, 1), dtype=int))
        with pytest.raises(TypeError):
            nf.load_balancing_loss(probs, np.zeros((2, 1)))

    def test_expert_load_rejects_row_mismatch(self):
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
        with pytest.raises(ValueError):
            nf.expert_load(probs=probs, topk_indices=np.zeros((3, 1), dtype=int))
        with pytest.raises(ValueError):
            nf.expert_load(topk_indices=np.zeros((0, 1), dtype=int))

    def test_routing_statistics_validation(self):
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
        with pytest.raises(ValueError):
            nf.routing_statistics(probs, np.zeros((3, 1), dtype=int))
        with pytest.raises(TypeError):
            nf.routing_statistics(probs, np.zeros((2, 1)))
        with pytest.raises(ValueError):
            nf.routing_statistics(probs, np.zeros((2, 1), dtype=int), topk_gates=np.zeros((2, 2)))
        with pytest.raises(ValueError):
            nf.routing_statistics(probs, np.zeros((2, 1), dtype=int), np.zeros((2, 1)), aux_loss=float("nan"))

    def test_routing_visualization_validation(self):
        probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
        with pytest.raises(ValueError):
            nf.routing_visualization_data(probs, np.zeros(2, dtype=int))
        with pytest.raises(TypeError):
            nf.routing_visualization_data(probs, num_bins=True)
        with pytest.raises(TypeError):
            nf.routing_visualization_data(probs, num_bins=2.9)
        with pytest.raises(ValueError):
            nf.routing_visualization_data(probs, num_bins=0)
        with pytest.raises(ValueError):
            nf.routing_visualization_data(np.array([[np.nan, 1.0]]))

    def test_entropy_confidence_reject_empty(self):
        with pytest.raises(ValueError):
            nf.router_entropy(np.zeros((0, 3)))
        with pytest.raises(ValueError):
            nf.router_confidence(np.zeros((0, 3)))

    def test_token_specialization_rejects_bad_features(self):
        probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
        with pytest.raises(ValueError):
            nf.token_specialization_split(probs, features=np.zeros((3, 2)))
        with pytest.raises(ValueError):
            nf.token_specialization_split(probs, features=np.zeros((4, 0)))


# --------------------------------------------------------------------------
# Pruning atomicity + training checkpoint pruning mask persistence
# --------------------------------------------------------------------------
class TestAuditPruningAtomicity:
    def test_compute_mask_rejects_bool_amount(self):
        from numpyforge.utils.pruning import compute_mask
        with pytest.raises(TypeError):
            compute_mask(np.ones((2, 2)), True)

    def test_apply_pruning_leaves_model_untouched_on_error(self):
        from numpyforge.utils.pruning import apply_pruning
        model = nf.Sequential([Dense(2, 2, seed=0), nf.Conv2D(1, 2, kernel_size=3, seed=1)])
        before = [p.data.copy() for p in model.parameters()]
        with pytest.raises((ValueError, TypeError)):
            apply_pruning(model, 0.5, dim=99)
        with pytest.raises((ValueError, TypeError)):
            apply_pruning(model, 0.5, method="random")
        for old, p in zip(before, model.parameters()):
            assert np.array_equal(old, p.data)
            assert p.mask is None


class TestAuditOptimizerStepAtomicity:
    def test_step_does_not_partially_update_on_shape_mismatch(self):
        from numpyforge.core.parameter import Parameter
        p1 = Parameter(np.ones(2), name="a")
        p2 = Parameter(np.ones(2), name="b")
        p1.grad[:] = 1.0
        p2.grad = np.ones(3)
        opt = SGD(lr=0.1)
        before = p1.data.copy()
        with pytest.raises(ValueError):
            opt.step([p1, p2])
        assert np.array_equal(p1.data, before)
        assert opt.state == {}


# --------------------------------------------------------------------------
# Parallel closed-guard and scale validation
# --------------------------------------------------------------------------
class TestAuditParallelSafety:
    def test_backends_reject_use_after_close(self):
        for backend in (nf.SequentialBackend(1), nf.ThreadBackend(1)):
            backend.close()
            with pytest.raises(RuntimeError):
                backend.execute(lambda v: v, [1])
            backend.close()  # idempotent

    def test_inference_parallel_rejects_use_after_close(self):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=SGD(), loss=MSE())
        ip = nf.InferenceParallel(model, num_workers=1, backend="thread")
        ip.close()
        with pytest.raises(RuntimeError):
            ip.predict(np.ones((2, 2)))
        ip.close()

    def test_data_parallel_rejects_use_after_close_and_bad_scale(self):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=SGD(), loss=MSE())
        runner = nf.DataParallelRunner(model, num_workers=1, backend="thread")
        with pytest.raises((TypeError, ValueError)):
            runner.accumulate_gradients(np.ones((2, 2)), np.zeros((2, 2)), scale=True)
        with pytest.raises(ValueError):
            runner.accumulate_gradients(np.ones((2, 2)), np.zeros((2, 2)), scale=float("inf"))
        runner.close()
        with pytest.raises(RuntimeError):
            runner.accumulate_gradients(np.ones((2, 2)), np.zeros((2, 2)))


# --------------------------------------------------------------------------
# Trainer numeric validation
# --------------------------------------------------------------------------
class TestAuditTrainerValidation:
    def _model(self):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=SGD(), loss=MSE())
        return model

    @pytest.mark.parametrize("bad", [True, "0.2"])
    def test_validation_split_rejects_bool_or_str(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.Trainer(self._model(), validation_split=bad)

    @pytest.mark.parametrize("bad", [True, "1.0"])
    def test_clip_options_reject_bool_or_str(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.Trainer(self._model(), clip_norm=bad)
        with pytest.raises((TypeError, ValueError)):
            nf.Trainer(self._model(), clip_value=bad)

    def test_verbose_rejects_negative_and_bool(self):
        with pytest.raises(ValueError):
            nf.Trainer(self._model(), verbose=-1)
        with pytest.raises(ValueError):
            nf.Trainer(self._model(), verbose=True)


# --------------------------------------------------------------------------
# Data augmentation validation
# --------------------------------------------------------------------------
class TestAuditAugmentationValidation:
    def test_gaussian_noise_rejects_bool_or_str_std(self):
        with pytest.raises((TypeError, ValueError)):
            nf.gaussian_noise(np.ones((1, 2, 2, 1)), std=True)
        with pytest.raises((TypeError, ValueError)):
            nf.gaussian_noise(np.ones((1, 2, 2, 1)), std="0.2")
        with pytest.raises(ValueError):
            nf.gaussian_noise(np.ones((1, 2, 2, 1)), std=float("nan"))

    def test_mixup_rejects_bool_alpha_and_num_classes(self):
        with pytest.raises((TypeError, ValueError)):
            nf.mixup(np.ones((2, 2)), np.array([0, 1]), alpha=True)
        with pytest.raises((TypeError, ValueError)):
            nf.mixup(np.ones((2, 2)), np.array([0, 1]), num_classes=True)


# --------------------------------------------------------------------------
# Subset index validation
# --------------------------------------------------------------------------
class TestAuditSubsetValidation:
    def test_rejects_float_and_str_indices(self):
        ds = nf.ArrayDataset(np.arange(10))
        with pytest.raises((TypeError, ValueError)):
            nf.Subset(ds, [0.7, 2.2])
        with pytest.raises((TypeError, ValueError)):
            nf.Subset(ds, ["1", "2"])

    def test_bool_mask_selects_true_positions(self):
        ds = nf.ArrayDataset(np.arange(5))
        sub = nf.Subset(ds, np.array([True, False, True, False, True]))
        assert sub.indices.tolist() == [0, 2, 4]
        assert [int(sub[i]) for i in range(3)] == [0, 2, 4]

    def test_empty_index_list_still_allowed(self):
        ds = nf.ArrayDataset(np.arange(5))
        assert len(nf.Subset(ds, [])) == 0


# --------------------------------------------------------------------------
# Profiling itemsize validation
# --------------------------------------------------------------------------
class TestAuditProfilingItemsize:
    def _model(self):
        return nf.Sequential([Dense(4, 3, seed=0)])

    @pytest.mark.parametrize("bad", [True, 2.5, 0, -8, "8"])
    def test_itemsize_is_validated(self, bad):
        from numpyforge.profiling.memory import (
            estimate_training_memory,
            gradient_memory,
            parameter_memory,
        )
        model = self._model()
        for fn in (parameter_memory, gradient_memory):
            with pytest.raises((TypeError, ValueError)):
                fn(model, itemsize=bad)
        with pytest.raises((TypeError, ValueError)):
            estimate_training_memory(model, itemsize=bad)


# --------------------------------------------------------------------------
# CSVLogger / ModelCheckpoint state safety
# --------------------------------------------------------------------------
class TestAuditCallbackStateSafety:
    def test_csv_logger_rejects_bad_separator(self):
        with pytest.raises(ValueError):
            nf.CSVLogger("/tmp/does-not-matter.csv", separator=";;")

    def test_model_checkpoint_keeps_best_when_save_fails(self, tmp_path):
        model = nf.Sequential([Dense(2, 2, seed=0)])
        model.compile(optimizer=SGD(), loss=MSE())
        X = np.ones((4, 2))
        y = np.zeros((4, 2))

        class FailingCheckpoint(nf.ModelCheckpoint):
            def _format_path(self, trainer, value):
                # Point at a path whose parent is a file, so save fails.
                blocker = tmp_path / "blocker"
                blocker.write_text("x", encoding="utf-8")
                return str(blocker / "model.npz")

        cb = FailingCheckpoint(str(tmp_path / "model.npz"), monitor="loss")
        with pytest.raises(Exception):
            model.fit(X, y, epochs=1, batch_size=2, verbose=0, callbacks=[cb])
        assert cb.best is None
        assert cb.best_epoch is None


# --------------------------------------------------------------------------
# Architecture numeric validation
# --------------------------------------------------------------------------
class TestAuditArchitectureValidation:
    @pytest.mark.parametrize("bad", ["0.5", True])
    def test_autoencoder_dropout_rejects_str_or_bool(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.Autoencoder(6, encoder_dims=(4,), dropout=bad)

    def test_denoising_autoencoder_rejects_bad_noise_params(self):
        with pytest.raises((TypeError, ValueError)):
            nf.DenoisingAutoencoder(6, noise_std=True)
        with pytest.raises((TypeError, ValueError)):
            nf.DenoisingAutoencoder(6, noise_std="0.1")
        with pytest.raises((TypeError, ValueError)):
            nf.DenoisingAutoencoder(6, noise_type="masking", mask_prob="0.5")
        with pytest.raises(ValueError):
            nf.DenoisingAutoencoder(6, noise_type="masking", mask_prob=1.5)

    @pytest.mark.parametrize("bad", [True, "0.001", 0.0, -1.0, float("nan")])
    def test_architecture_lr_is_validated(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.MLP(2, 2, hidden_dims=(4,), lr=bad)

    @pytest.mark.parametrize("bad", ["0.2", True])
    def test_mlp_and_cnn_dropout_reject_str_or_bool(self, bad):
        with pytest.raises((TypeError, ValueError)):
            nf.MLP(2, 2, hidden_dims=(4,), dropout=bad)
        with pytest.raises((TypeError, ValueError)):
            nf.BasicCNN(input_shape=(8, 8, 1), num_classes=2, dropout=bad)
