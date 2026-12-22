"""Run M0–M5 on small artificial scores before reserving GPU time."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .data import Dialogue, Message, NONE, VERTICALS
from .moe_compare import compare
from .moe_oof import plan
from .pair_io import read, save


def check():
    rng = np.random.default_rng(42)
    def make(i):
        return Dialogue(i, str(i), VERTICALS[i%4], (Message(False, f'{i} 100 200'),),
                        [NONE, '100', '200', '300', NONE][i%5])
    train = [make(i) for i in range(300)]
    val = [make(i) for i in range(299, 340)]
    folds = plan(train, val)
    assert 299 not in folds['val'][0]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k, (tr, te) in folds.items():
            if k != 'val':
                assert not set(tr).intersection(te)
            rows = []
            for i in te:
                d = (val if k=='val' else train)[i]
                prices = [] if i%11==0 else ['100','200']
                n = len(prices)
                rows.append(dict(idx=i, id=d.chat_id, fold=k, opts=[NONE]+prices, union=prices,
                    qa=rng.normal(size=n).tolist(), r3=rng.random(n).tolist(),
                    l2=rng.dirichlet(np.ones(n+1)).tolist(), d1=float(rng.random()),
                    t2=rng.random(n).tolist(), cat=rng.random(n).tolist()))
            (root/k).mkdir()
            save(root/k/'scores.json', rows)
        compare(root, train, val, folds)
        assert set(read(root/'metrics.json')) == {f'M{i}' for i in range(6)}
        with np.load(root/'fusion/predictions.npz') as z:
            for key in z.files:
                assert np.allclose(z[key][::11,0], 1)
    print('Самопроверка M0–M5 на искусственных скорах завершена.')
