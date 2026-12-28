"""Tests for datasets, DataLoader, preprocessing, splitting and augmentations."""

from __future__ import annotations

import numpy as np
import pytest

from numpyforge.data import (
    ArrayDataset,
    CSVDataset,
    DataLoader,
    Dataset,
    LabelEncoder,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    StandardScaler,
    Subset,
    augment_batch,
    compute_class_weights,
    gaussian_noise,
    load_csv,
    mixup,
    random_horizontal_flip,
    random_translate,
    train_test_split,
)


# -------------------------------------------------------------------- datasets
class TestDatasets:
    def test_array_dataset_xy_and_single(self):
        X = np.arange(12.0).reshape(4, 3)
        y = np.array([0, 1, 0, 1])
        ds = ArrayDataset(X, y)
        assert len(ds) == 4
        x0, y0 = ds[0]
        assert np.array_equal(x0, X[0]) and y0 == 0
        assert np.array_equal(ds[-1][0], X[-1]) and ds[-1][1] == 1
        xb, yb = ds[[0, 2]]
        assert np.array_equal(xb, X[[0, 2]]) and np.array_equal(yb, [0, 0])
        xm, ym = ds[np.array([True, False, True, False])]
        assert np.array_equal(xm, X[[0, 2]]) and np.array_equal(ym, [0, 0])
        items = list(ds)
        assert len(items) == 4 and np.array_equal(items[1][0], X[1])
        with pytest.raises(IndexError):
            ds[4]
        with pytest.raises(IndexError):
            ds[-5]

        Xonly = ArrayDataset(X)
        assert Xonly.y is None
        assert np.array_equal(Xonly[1], X[1])
        assert np.array_equal(Xonly[[1, 3]], X[[1, 3]])
        assert len(list(Xonly)) == 4
        with pytest.raises(ValueError):
            ArrayDataset(np.array(1.0))
        with pytest.raises(ValueError):
            ArrayDataset(X, np.array(1))
        with pytest.raises(ValueError):
            ArrayDataset(X, y[:-1])
        with pytest.raises(NotImplementedError):
            len(Dataset())
        with pytest.raises(NotImplementedError):
            Dataset()[0]

    def test_subset(self):
        ds = ArrayDataset(np.arange(20.0).reshape(10, 2), np.arange(10))
        sub = Subset(ds, [1, 5, 7])
        assert len(sub) == 3
        assert sub[1][0].tolist() == [10.0, 11.0] and sub[1][1] == 5
        assert [int(item[1]) for item in sub[[2, 0]]] == [7, 1]
        assert [int(item[1]) for item in sub] == [1, 5, 7]
        assert Subset(ds, []).indices.dtype == np.int64 and len(Subset(ds, [])) == 0
        with pytest.raises(IndexError):
            Subset(ds, [0, 10])
        with pytest.raises(IndexError):
            Subset(ds, [-1])
        with pytest.raises(ValueError):
            Subset(ds, np.zeros((2, 2), dtype=int))
        # Any object with __len__ and __getitem__ can back a Subset.
        assert Subset([10, 20, 30], [2, 0])[1] == 10
        with pytest.raises(TypeError):
            Subset(object(), [0])

    def test_array_dataset_split(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 3))
        y = rng.normal(size=(20, 2))
        ds = ArrayDataset(X, y)
        (train, test) = ds.split(test_size=0.25, seed=1)
        assert isinstance(train, ArrayDataset) and isinstance(test, ArrayDataset)
        assert len(train) == 15 and len(test) == 5
        assert train.X.shape == (15, 3) and train.y.shape == (15, 2)
        train2, test2 = ds.split(test_size=0.25, seed=1)
        assert np.array_equal(train.X, train2.X) and np.array_equal(test.y, test2.y)

        train, val, test = ds.split(test_size=0.25, val_size=0.25, seed=2)
        assert (len(train), len(val), len(test)) == (10, 5, 5)

        xu = rng.normal(size=(10, 2))
        only = ArrayDataset(xu)
        split = only.split(test_size=0.2, shuffle=False)
        # train comes first; with shuffle=False the test split is the first slice.
        assert len(split) == 2
        assert np.array_equal(split[0].X, xu[2:]) and np.array_equal(split[1].X, xu[:2])
        train, val, test = only.split(test_size=0.2, val_size=0.3, shuffle=False)
        assert np.array_equal(train.X, xu[5:]) and np.array_equal(val.X, xu[2:5])
        assert np.array_equal(test.X, xu[:2])

        # stratified split keeps class ratios
        ys = np.array([0] * 10 + [1] * 10)
        Xs = np.arange(40.0).reshape(20, 2)
        ds_s = ArrayDataset(Xs, ys)
        tr, te = ds_s.split(test_size=0.2, stratify=True, seed=0)
        assert np.bincount(te.y, minlength=2).tolist() == [2, 2]
        assert np.bincount(tr.y, minlength=2).tolist() == [8, 8]

    def test_load_csv_numeric_and_categorical(self, tmp_path):
        numeric = tmp_path / "numeric.csv"
        numeric.write_text("a,b,target\n1,2,10.5\n3,4,20.5\n5,6,30.0\n", encoding="utf-8")
        X, y, names, classes = load_csv(numeric)
        assert names == ["a", "b"] and classes is None
        assert np.allclose(X, [[1, 2], [3, 4], [5, 6]])
        assert y.dtype == np.float64 and np.allclose(y, [10.5, 20.5, 30.0])

        # target by name, explicit feature order
        X2, y2, names2, classes2 = load_csv(numeric, target_column="b", feature_columns=["target", "a"])
        assert names2 == ["target", "a"]
        assert np.allclose(X2, [[10.5, 1], [20.5, 3], [30.0, 5]])
        assert np.allclose(y2, [2, 4, 6])

        categorical = tmp_path / "cat.csv"
        categorical.write_text(
            "f1,f2,label\n1,2,cat\n3,4,dog\n5,6,bird\n7,8,cat\n", encoding="utf-8"
        )
        Xc, yc, namesc, classesc = load_csv(categorical)
        assert namesc == ["f1", "f2"]
        assert classesc == ["bird", "cat", "dog"]  # sorted alphabetically
        assert yc.dtype == np.int64 and yc.tolist() == [1, 2, 0, 1]

        # numeric target forced categorical stays str-sorted
        Xn, yn, _, classes_n = load_csv(numeric, categorical_target=True)
        assert classes_n == ["10.5", "20.5", "30.0"]
        assert yn.tolist() == [0, 1, 2]
        with pytest.raises(ValueError):
            load_csv(categorical, categorical_target=False)

        # no-header, alternate delimiter, negative target index
        noheader = tmp_path / "noheader.txt"
        noheader.write_text("1;2;3\n4;5;6\n", encoding="utf-8")
        Xh, yh, namesh, classesh = load_csv(
            noheader, delimiter=";", has_header=False, target_column=-1
        )
        assert namesh == ["0", "1"] and classesh is None
        assert np.allclose(Xh, [[1, 2], [4, 5]]) and np.allclose(yh, [3, 6])

        ds = CSVDataset(numeric, target_column="target")
        assert isinstance(ds, ArrayDataset)
        assert ds.feature_names == ["a", "b"] and ds.target_classes is None
        assert np.allclose(ds.X, X) and np.allclose(ds.y, y)
        ds2 = CSVDataset(categorical)
        assert ds2.target_classes == ["bird", "cat", "dog"]

    def test_load_csv_errors(self, tmp_path):
        empty = tmp_path / "empty.csv"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_csv(empty)
        header_only = tmp_path / "header.csv"
        header_only.write_text("a,b\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no data rows"):
            load_csv(header_only)
        ragged = tmp_path / "ragged.csv"
        ragged.write_text("a,b\n1,2\n3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="columns"):
            load_csv(ragged)
        bad = tmp_path / "bad.csv"
        bad.write_text("a,b\nx,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Non-numeric"):
            load_csv(bad)
        good = tmp_path / "good.csv"
        good.write_text("a,b\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not found"):
            load_csv(good, target_column="missing")
        with pytest.raises(IndexError):
            load_csv(good, target_column=5)
        with pytest.raises(IndexError):
            load_csv(good, target_column=-5)
        with pytest.raises(TypeError):
            load_csv(good, target_column=1.5)
        with pytest.raises(ValueError, match="feature"):
            load_csv(good, target_column="a", feature_columns=["a"])
        # A "header" with no columns left for features.
        onecol = tmp_path / "onecol.csv"
        onecol.write_text("target\n1\n2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="at least one feature"):
            load_csv(onecol)
        # Blank lines are skipped.
        blanks = tmp_path / "blanks.csv"
        blanks.write_text("a,t\n\n1,2\n   \n3,4\n", encoding="utf-8")
        Xb, yb, _, _ = load_csv(blanks)
        assert Xb.shape == (2, 1) and yb.tolist() == [2.0, 4.0]


# ------------------------------------------------------------------- DataLoader
class TestDataLoader:
    def test_batching_shapes_and_drop_last(self):
        X = np.arange(20.0).reshape(10, 2)
        y = np.arange(10)
        loader = DataLoader(ArrayDataset(X, y), batch_size=4)
        batches = list(loader)
        assert len(loader) == 3 and len(batches) == 3
        assert [b[0].shape[0] for b in batches] == [4, 4, 2]
        assert np.array_equal(np.concatenate([b[0] for b in batches]), X)
        assert np.array_equal(np.concatenate([b[1] for b in batches]), y)
        # Iterating again without shuffle gives the same order.
        again = list(loader)
        assert np.array_equal(again[0][0], batches[0][0])

        drop = DataLoader((X, y), batch_size=4, drop_last=True)
        assert len(drop) == 2 and [b[0].shape[0] for b in drop] == [4, 4]

    def test_tuple_and_array_inputs_without_targets(self):
        X = np.arange(12.0).reshape(6, 2)
        for source in (X, (X,), ArrayDataset(X)):
            if isinstance(source, tuple):
                continue
            loader = DataLoader(source, batch_size=2)
            batches = list(loader)
            assert len(batches) == 3 and batches[0].shape == (2, 2)
            assert np.array_equal(np.concatenate(batches), X)
        # (X, y) tuple is interpreted as a dataset pair.
        y = np.arange(6)
        loader = DataLoader((X, y), batch_size=4, shuffle=False)
        xs, ys = next(iter(loader))
        assert xs.shape == (4, 2) and ys.tolist() == [0, 1, 2, 3]

    def test_shuffle_is_seeded(self):
        X = np.arange(30.0).reshape(15, 2)
        a = DataLoader(X, batch_size=5, shuffle=True, seed=4)
        b = DataLoader(X, batch_size=5, shuffle=True, seed=4)
        c = DataLoader(X, batch_size=5, shuffle=True, seed=5)
        ba = [batch[:, 0].tolist() for batch in a]
        bb = [batch[:, 0].tolist() for batch in b]
        bc = [batch[:, 0].tolist() for batch in c]
        assert ba == bb and ba != bc
        # Each epoch reshuffles with the loader's own RNG stream.
        second = [batch[:, 0].tolist() for batch in a]
        assert second != ba
        # All samples still appear exactly once per epoch.
        assert sorted(sum(ba, [])) == [2.0 * i for i in range(15)]
        assert sorted(sum(second, [])) == [2.0 * i for i in range(15)]

    def test_subset_generic_dataset_and_collate_fn(self):
        ds = ArrayDataset(np.arange(10.0).reshape(5, 2), np.arange(5))
        sub = Subset(ds, [4, 2, 0])
        loader = DataLoader(sub, batch_size=2)
        batches = list(loader)
        assert [b[1].tolist() for b in batches] == [[4, 2], [0]]

        class PointDataset(Dataset):
            def __len__(self):
                return 3

            def __getitem__(self, i):
                return {"x": np.array([float(i)]), "y": i}

        l2 = DataLoader(PointDataset(), batch_size=2, collate_fn=lambda items: [it["y"] for it in items])
        assert list(l2) == [[0, 1], [2]]
        # Without collate_fn, a custom dataset returning arrays is stacked.
        class ArrayDS(Dataset):
            def __len__(self):
                return 3

            def __getitem__(self, i):
                return np.array([i, i + 1])

        assert [b.tolist() for b in DataLoader(ArrayDS(), batch_size=2)] == [[[0, 1], [1, 2]], [[2, 3]]]

        # Empty dataset and invalid arguments.
        empty = DataLoader(ArrayDataset(np.zeros((0, 2))), batch_size=2)
        assert len(empty) == 0 and list(empty) == []
        assert len(DataLoader(ArrayDataset(np.zeros((0, 2))), batch_size=2, drop_last=True)) == 0
        assert len(DataLoader(np.zeros((3, 2)), batch_size=5)) == 1
        with pytest.raises(ValueError):
            DataLoader(ArrayDataset(np.zeros((2, 2))), batch_size=0)
        with pytest.raises(ValueError):
            DataLoader(ArrayDataset(np.zeros((2, 2))), batch_size=True)
        with pytest.raises(ValueError):
            DataLoader(ArrayDataset(np.zeros((2, 2))), batch_size=1.5)
        # Any indexable sequence works as a dataset.
        assert [b.tolist() for b in DataLoader([1, 2, 3], batch_size=2)] == [[1, 2], [3]]
        with pytest.raises(TypeError):
            DataLoader(42, batch_size=2)
        with pytest.raises(TypeError):
            DataLoader(iter([1, 2]), batch_size=2)
        with pytest.raises(TypeError):
            DataLoader(ArrayDataset(np.zeros((2, 2))), collate_fn=5)


# ---------------------------------------------------------------- preprocessing
class TestPreprocessing:
    def test_standard_scaler(self):
        X = np.array([[1.0, 2.0, 5.0], [3.0, 2.0, 7.0], [5.0, 2.0, 9.0]])
        sc = StandardScaler()
        with pytest.raises(RuntimeError):
            sc.transform(X)
        Xt = sc.fit_transform(X)
        assert np.allclose(Xt.mean(axis=0), 0.0)
        # Constant columns have zero variance and are left centered at 0 (scale 1).
        assert np.allclose(Xt[:, 1], 0.0)
        assert np.allclose(sc.scale_[1], 1.0)
        assert np.allclose(sc.inverse_transform(Xt), X)
        assert np.allclose(StandardScaler(with_mean=False).fit_transform(X), X / sc.scale_)
        only_std = StandardScaler(with_mean=False, with_std=False).fit_transform(X)
        assert np.allclose(only_std, X)
        state = sc.state_dict()
        sc2 = StandardScaler().load_state_dict(state)
        assert sc2.n_features_in_ == 3 and np.allclose(sc2.transform(X), Xt)
        with pytest.raises(ValueError):
            sc.transform(np.ones((2, 2)))
        with pytest.raises(ValueError):
            StandardScaler().fit(np.ones(3))
        with pytest.raises(ValueError):
            StandardScaler().fit(np.zeros((0, 2)))
        with pytest.raises(TypeError):
            StandardScaler().fit(np.array([["a", "b"]]))

    def test_minmax_scaler_and_normalizer(self):
        X = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 20.0]])
        mm = MinMaxScaler()
        with pytest.raises(RuntimeError):
            mm.transform(X)
        Xt = mm.fit_transform(X)
        assert np.allclose(Xt.min(axis=0), 0.0) and np.allclose(Xt.max(axis=0), 1.0)
        assert np.allclose(Xt[:, 1], [0.0, 1.0, 1.0])
        # A genuinely constant column maps to the lower bound (not NaN) and
        # round-trips through inverse_transform.
        const = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0]])
        mm_const = MinMaxScaler()
        out_const = mm_const.fit_transform(const)
        assert np.allclose(out_const[:, 1], 0.0)
        assert np.allclose(mm_const.inverse_transform(out_const), const)
        assert np.allclose(mm.inverse_transform(Xt), X)
        rng = MinMaxScaler(feature_range=(-1.0, 2.0)).fit(X)
        assert rng.transform(X).min(axis=0)[0] == pytest.approx(-1.0)
        assert rng.transform(X).max(axis=0)[0] == pytest.approx(2.0)
        assert np.allclose(rng.inverse_transform(rng.transform(X)), X)
        with pytest.raises(ValueError):
            MinMaxScaler((1.0, 1.0))
        with pytest.raises(RuntimeError):
            MinMaxScaler().inverse_transform(X)
        with pytest.raises(ValueError):
            mm.transform(np.ones((2, 3)))

        Z = np.array([[3.0, 4.0], [1.0, -2.0], [0.0, 0.0]])
        l2 = Normalizer("l2").fit_transform(Z)
        assert np.allclose(np.linalg.norm(l2, axis=1), [1.0, 1.0, 0.0])
        l1 = Normalizer("l1").fit_transform(Z)
        assert np.allclose(np.abs(l1).sum(axis=1), [1.0, 1.0, 0.0])
        mx = Normalizer("max").fit_transform(Z)
        assert np.allclose(np.abs(mx).max(axis=1), [1.0, 1.0, 0.0])
        with pytest.raises(ValueError):
            Normalizer("l3")

    def test_label_encoder(self):
        enc = LabelEncoder()
        y = np.array(["dog", "cat", "bird", "cat"])
        with pytest.raises(RuntimeError):
            enc.transform(y)
        codes = enc.fit_transform(y)
        # numpy.unique sorts classes: bird, cat, dog
        assert enc.classes_.tolist() == ["bird", "cat", "dog"]
        assert codes.tolist() == [2, 1, 0, 1]
        assert enc.inverse_transform(codes).tolist() == y.tolist()
        assert enc.transform(["bird"]).tolist() == [0]
        with pytest.raises(ValueError, match="Unknown label"):
            enc.transform(["fish"])
        with pytest.raises(ValueError):
            enc.inverse_transform([3])
        with pytest.raises(ValueError):
            enc.fit([])
        with pytest.raises(RuntimeError):
            LabelEncoder().inverse_transform([0])

    def test_one_hot_encoder(self):
        enc = OneHotEncoder()
        y = np.array([0, 2, 1, 2])
        with pytest.raises(RuntimeError):
            enc.transform(y)
        oh = enc.fit_transform(y)
        assert oh.shape == (4, 3) and enc.n_classes_ == 3
        assert np.array_equal(oh, np.eye(3)[y])
        assert np.array_equal(enc.inverse_transform(oh), y)
        assert np.allclose(oh.sum(axis=1), 1.0)
        enc_fixed = OneHotEncoder(num_classes=5)
        oh2 = enc_fixed.fit_transform(y)
        assert oh2.shape == (4, 5) and np.array_equal(enc_fixed.inverse_transform(oh2), y)
        with pytest.raises(ValueError):
            OneHotEncoder(num_classes=2).fit(y)
        with pytest.raises(ValueError):
            enc.transform(np.array([3]))
        with pytest.raises(ValueError):
            enc.transform(np.array([-1]))
        with pytest.raises(TypeError):
            OneHotEncoder().fit(np.array([0.0, 1.0]))
        with pytest.raises(ValueError):
            OneHotEncoder().fit(np.array([]))
        with pytest.raises(ValueError):
            enc.inverse_transform(np.zeros((2, 2)))
        with pytest.raises(ValueError):
            OneHotEncoder(num_classes=0)
        # fixed num_classes is respected when refitting with a larger label set
        enc_ref = OneHotEncoder(num_classes=4).fit([0, 1, 2])
        assert enc_ref.n_classes_ == 4

    def test_compute_class_weights(self):
        y = np.array([0, 0, 0, 1])
        w = compute_class_weights(y)
        # counts 3,1 -> n/(2*c): 4/6, 4/2 = 0.6667, 2.0 -> normalized by mean 1.3333 -> 0.5, 1.5
        assert np.allclose(w, [0.5, 1.5])
        raw = compute_class_weights(y, normalize=False)
        assert np.allclose(raw, [4 / 6, 2.0])
        assert raw.mean() == pytest.approx((4 / 6 + 2.0) / 2)
        assert np.allclose(compute_class_weights(np.array([0, 1, 0, 1])), [1.0, 1.0])
        with pytest.raises(ValueError, match="no samples"):
            compute_class_weights(np.array([0, 0, 1]), num_classes=3)
        with pytest.raises(ValueError):
            compute_class_weights(np.array([0, 2]), num_classes=2)
        with pytest.raises(ValueError):
            compute_class_weights(np.array([]))
        with pytest.raises(TypeError):
            compute_class_weights(np.array([0.0, 1.0]))
        with pytest.raises(ValueError):
            compute_class_weights(np.array([-1, 0]))


# ------------------------------------------------------------------ train split
class TestTrainTestSplit:
    def test_shapes_and_order(self):
        X = np.arange(20.0).reshape(10, 2)
        y = np.arange(10)
        out = train_test_split(X, y, test_size=0.2, seed=0)
        assert len(out) == 4
        Xtr, Xte, ytr, yte = out
        assert Xtr.shape == (8, 2) and Xte.shape == (2, 2)
        assert len(ytr) == 8 and len(yte) == 2
        assert np.array_equal(Xtr, X[ytr])
        assert np.array_equal(Xte, X[yte])
        assert sorted(np.concatenate([ytr, yte]).tolist()) == list(range(10))

        tr, va, te = train_test_split(X, test_size=2, val_size=3, seed=1)
        assert (len(tr), len(va), len(te)) == (5, 3, 2)
        Xtr, Xva, Xte, ytr, yva, yte = train_test_split(X, y, test_size=0.2, val_size=0.3, seed=1)
        assert (len(Xtr), len(Xva), len(Xte)) == (5, 3, 2)
        assert np.array_equal(Xva, X[yva]) and np.array_equal(Xte, X[yte])

        # Non-shuffled split keeps original order: test is the first slice.
        Xtr, Xte = train_test_split(X, test_size=0.2, shuffle=False)
        assert np.array_equal(Xte, X[:2]) and np.array_equal(Xtr, X[2:])
        Xtr, Xva, Xte = train_test_split(X, test_size=2, val_size=3, shuffle=False)
        assert np.array_equal(Xte, X[:2]) and np.array_equal(Xva, X[2:5])
        assert np.array_equal(Xtr, X[5:])

        # Seeded determinism differs from unseeded/shuffled.
        a = train_test_split(X, test_size=0.3, seed=9)
        b = train_test_split(X, test_size=0.3, seed=9)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))

    def test_stratified_split(self):
        y = np.array([0] * 12 + [1] * 6 + [2] * 2)
        X = np.arange(len(y) * 2, dtype=float).reshape(-1, 2)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, seed=0)
        # 30% of 20 = 6 test samples: quotas for counts (12, 6, 2) are
        # exact (3.6, 1.8, 0.6); largest remainder allocates (4, 2, 0).
        assert len(yte) == 6
        assert np.bincount(yte, minlength=3).tolist() == [4, 2, 0]
        assert np.bincount(ytr, minlength=3).tolist() == [8, 4, 2]
        assert sorted(np.concatenate([ytr, yte]).tolist()) == sorted(y.tolist())

        Xtr, Xva, Xte, ytr, yva, yte = train_test_split(
            X, y, test_size=0.2, val_size=0.2, stratify=y, seed=1
        )
        assert len(yva) == 4 and len(yte) == 4 and len(ytr) == 12
        assert sum(len(v) for v in (ytr, yva, yte)) == len(y)
        assert sorted(np.concatenate([ytr, yva, yte]).tolist()) == sorted(y.tolist())
        # shuffle=False with stratify keeps index order within each class
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, shuffle=False)
        # Quotas for counts (12, 6, 2) with total 5: integer numerators
        # (60, 30, 10) over 20 give base (3, 1, 0) and remainders (0, 10, 10);
        # the largest-remainder seat goes to class 1 (stable tie break) -> (3, 2, 0).
        expected_test = np.concatenate(
            [np.flatnonzero(y == 0)[:3], np.flatnonzero(y == 1)[:2], np.flatnonzero(y == 2)[:0]]
        )
        assert np.array_equal(Xte, X[expected_test])
        assert np.array_equal(yte, y[expected_test])

        with pytest.raises(ValueError):
            train_test_split(X, y, test_size=0.2, stratify=y[:-1])

    def test_validation(self):
        X = np.arange(12.0).reshape(6, 2)
        with pytest.raises(ValueError):
            train_test_split()
        with pytest.raises(ValueError):
            train_test_split(np.zeros((0, 2)))
        with pytest.raises(ValueError):
            train_test_split(X, np.arange(5), test_size=0.2)
        with pytest.raises(ValueError):
            train_test_split(X, test_size=0.0)
        with pytest.raises(ValueError):
            train_test_split(X, test_size=1.0)
        with pytest.raises(TypeError):
            train_test_split(X, test_size="2")
        with pytest.raises(TypeError):
            train_test_split(X, test_size=True)
        with pytest.raises(ValueError):
            train_test_split(X, test_size=6)
        with pytest.raises(ValueError):
            train_test_split(X, test_size=4, val_size=2)
        with pytest.raises(ValueError):
            train_test_split(np.array([[1.0]]), test_size=0.5)  # floor -> 1 leaves nothing
        # integer test_size works with a remaining train set
        tr, te = train_test_split(X, test_size=2, seed=0)
        assert tr.shape == (4, 2) and te.shape == (2, 2)


# ------------------------------------------------------------------- augment
class TestAugmentations:
    def _images(self, n=6):
        rng = np.random.default_rng(0)
        return rng.normal(size=(n, 5, 5, 2))

    def test_horizontal_flip(self):
        imgs = self._images()
        labels = np.arange(len(imgs))
        out, out_labels = random_horizontal_flip(imgs, labels, p=1.0, rng=np.random.default_rng(0))
        assert np.array_equal(out, imgs[:, :, ::-1, :])
        assert out_labels is labels
        assert np.array_equal(random_horizontal_flip(imgs, p=0.0, rng=np.random.default_rng(0)), imgs)
        # returns just images when labels not given
        flipped = random_horizontal_flip(imgs, p=1.0, rng=np.random.default_rng(0))
        assert isinstance(flipped, np.ndarray)
        rng1 = np.random.default_rng(3)
        rng2 = np.random.default_rng(3)
        assert np.array_equal(random_horizontal_flip(imgs, p=0.5, rng=rng1), random_horizontal_flip(imgs, p=0.5, rng=rng2))
        # only some images should be flipped for p=0.5
        out = random_horizontal_flip(imgs, p=0.5, rng=np.random.default_rng(0))
        assert not np.array_equal(out, imgs)
        with pytest.raises(ValueError):
            random_horizontal_flip(imgs, p=1.5)
        with pytest.raises(ValueError):
            random_horizontal_flip(np.zeros((2, 3, 3)))

    def test_gaussian_noise(self):
        imgs = np.zeros((100, 4, 4, 1))
        noisy, labels = gaussian_noise(imgs, [1] * 100, std=0.5, rng=np.random.default_rng(0))
        assert noisy.shape == imgs.shape and labels == [1] * 100
        assert abs(noisy.mean()) < 0.05
        assert noisy.std() == pytest.approx(0.5, rel=0.05)
        zero = gaussian_noise(imgs, std=0.0, rng=np.random.default_rng(0))
        assert np.all(zero == 0.0)
        assert isinstance(gaussian_noise(imgs, std=0.1, rng=np.random.default_rng(0)), np.ndarray)
        with pytest.raises(ValueError):
            gaussian_noise(imgs, std=-0.1)
        with pytest.raises(ValueError):
            gaussian_noise(np.zeros(4))

    def test_random_translate(self):
        imgs = np.zeros((2, 4, 4, 1))
        imgs[:, 2, 2, :] = 1.0
        out, labels = random_translate(imgs, ["a", "b"], max_shift=1, rng=np.random.default_rng(0))
        assert out.shape == imgs.shape and labels == ["a", "b"]
        assert np.all(out.sum(axis=(1, 2, 3)) == 1.0)  # one-hot value preserved
        assert not np.array_equal(out, imgs)  # at least one moved (practically certain)
        # max_shift=0 leaves images unchanged
        assert np.array_equal(random_translate(imgs, max_shift=0, rng=np.random.default_rng(0)), imgs)
        # deterministic
        a = random_translate(imgs, max_shift=2, rng=np.random.default_rng(5))
        b = random_translate(imgs, max_shift=2, rng=np.random.default_rng(5))
        assert np.array_equal(a, b)
        # pixel at the border can be shifted out and leaves a zero fill
        border = np.zeros((1, 3, 3, 1))
        border[0, 0, 0, 0] = 1.0
        outputs = [
            random_translate(border, max_shift=1, rng=np.random.default_rng(seed))
            for seed in range(10)
        ]
        assert all(0.0 <= o.sum() <= 1.0 for o in outputs)  # shifted out -> zero fill
        assert all(o.shape == border.shape for o in outputs)
        assert any(o[0, 0, 0, 0] == 0.0 for o in outputs)  # at least one shift moved it
        assert any(o.sum() == 1.0 for o in outputs)  # shifts within bounds keep it
        assert any(o.sum() == 0.0 for o in outputs)  # shifts past the corner drop it
        with pytest.raises(ValueError):
            random_translate(imgs, max_shift=-1)
        with pytest.raises(ValueError):
            random_translate(imgs, max_shift=1.5)
        with pytest.raises(ValueError):
            random_translate(imgs, max_shift=True)
        with pytest.raises(ValueError):
            random_translate(np.zeros((2, 3, 3)))

    def test_mixup(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
        y = np.array([0, 1, 2])
        mx, my = mixup(X, y, alpha=0.4, rng=np.random.default_rng(2))
        assert mx.shape == X.shape and my.shape == (3, 3)
        assert np.allclose(my.sum(axis=1), 1.0) and np.all(my >= 0)
        assert np.all(mx >= X.min(axis=0)) and np.all(mx <= X.max(axis=0))
        # same rng -> same mix
        mx2, my2 = mixup(X, y, alpha=0.4, rng=np.random.default_rng(2))
        assert np.array_equal(mx, mx2) and np.array_equal(my, my2)
        # alpha <= 0 returns unchanged x and one-hot float targets
        same_x, same_y = mixup(X, y, alpha=0.0)
        assert np.array_equal(same_x, X.astype(float))
        assert np.array_equal(same_y, np.eye(3))
        # 2-D soft targets pass through unchanged at alpha <= 0
        soft = np.array([[0.5, 0.5], [0.2, 0.8], [1.0, 0.0]])
        sx, sy = mixup(X, soft, alpha=0.0)
        assert np.array_equal(sy, soft)
        assert sy.dtype == np.float64
        # explicit num_classes
        mx3, my3 = mixup(X, y, alpha=0.0, num_classes=5)
        assert my3.shape == (3, 5) and np.array_equal(my3[:, :3], np.eye(3))
        with pytest.raises(ValueError):
            mixup(X, y[:-1], alpha=0.1)
        with pytest.raises(TypeError):
            mixup(X, np.array([0.1, 0.2, 0.3]), alpha=0.1)
        with pytest.raises(ValueError):
            mixup(X, y, alpha=0.1, num_classes=2)
        with pytest.raises(ValueError):
            mixup(X, np.zeros((3, 2, 1)), alpha=0.1)
        with pytest.raises(ValueError):
            mixup(np.array(1.0), y, alpha=0.1)

    def test_augment_batch_pipeline(self):
        imgs = self._images()
        labels = np.arange(len(imgs))
        out, out_labels = augment_batch(
            imgs,
            labels,
            horizontal_flip=1.0,
            max_shift=1,
            noise_std=0.1,
            rng=np.random.default_rng(0),
        )
        assert out.shape == imgs.shape and out_labels is labels
        assert not np.array_equal(out, imgs)
        # Deterministic with a seeded rng passed in.
        a = augment_batch(imgs, horizontal_flip=0.5, max_shift=1, noise_std=0.05, rng=np.random.default_rng(1))
        b = augment_batch(imgs, horizontal_flip=0.5, max_shift=1, noise_std=0.05, rng=np.random.default_rng(1))
        assert np.array_equal(a, b)
        # All-disabled pipeline returns the same values.
        unchanged = augment_batch(imgs, horizontal_flip=0.0, max_shift=0, noise_std=0.0)
        assert np.array_equal(unchanged, imgs)
        # Global RNG path is usable (no rng argument).
        out_global = augment_batch(imgs, horizontal_flip=1.0)
        assert np.array_equal(out_global, imgs[:, :, ::-1, :])
