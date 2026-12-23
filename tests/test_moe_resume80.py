import ast
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from scripts.moe_resume80 import SOURCE, TARGET, build


def unpack(path):
    cells=json.loads(path.read_text())["cells"]
    src="".join(cells[2]["source"])
    return ast.literal_eval(ast.parse(src).body[0].value)


def functions(source,names,scope):
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(tree,"notebook","exec"),scope)
    return scope


class Resume(unittest.TestCase):
    def setUp(self):
        self.old=unpack(SOURCE)
        self.new=unpack(TARGET)

    def test_profile(self):
        self.assertEqual(TARGET.read_text(),build())
        self.assertEqual({p for p in self.old if self.old[p]!=self.new[p]},
                         {'avito_price/moe_oof.py','avito_price/budget_models.py'})
        for k,s in self.new.items():
            if k.endswith('.py'):
                compile(s,k,'exec')
        micro=functions(self.new['avito_price/budget_models.py'],['resume_micro'],{})['resume_micro']
        for size in (16,32):
            self.assertEqual(micro({'micro':2},size),size)
            self.assertEqual(micro({'micro':8,'profile':'a100_80'},size),8)
        self.assertIn('batch=32, microbatch=16',self.new['avito_price/moe_oof.py'])

    def test_continue_and_reject_changed_inputs(self):
        from avito_price.stage4_store import digest
        from avito_price.pair_io import read,save
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            hashes=[]
            for bundle in (self.old,self.new):
                hashes.append({Path(k).name:hashlib.sha256(v.encode()).hexdigest()
                               for k,v in bundle.items() if k.endswith('.py')})
            pkg=root/'code'
            pkg.mkdir()
            for p,v in self.new.items():
                if p.endswith('.py'):
                    (pkg/Path(p).name).write_text(v)
            for name in ['train','val']:
                (root/(name+'.csv')).write_text(name)
            folds={'0':[[1],[0]],'1':[[0],[1]],'val':[[0,1],[0]]}
            save(root/'folds.json',folds)
            save(root/'manifest.json',dict(code=hashes[0],keep=False,
                 data=[digest(root/(n+'.csv')) for n in ('train','val')]))
            before=digest(root/'manifest.json')
            (root/'0').mkdir()
            save(root/'0/scores.json',[])
            job=Mock()
            env={'MOE20_CODE':json.dumps(hashes[0]),'MOE80_CODE':json.dumps(hashes[1])}
            scope=dict(__file__=str(pkg/'moe_oof.py'),digest=digest,read=read,save=save,
                       load_dialogues=lambda *a:[0,1],plan=lambda *a:folds,run_fold=job,Path=Path)
            main=functions(self.new['avito_price/moe_oof.py'],['main'],scope)['main']
            with patch.dict(os.environ,env):
                main(root,'0')
                job.assert_not_called()
                main(root,'1')
                job.assert_called_once_with(root/'1',[0],[1],[1],False)
                self.assertEqual(digest(root/'manifest.json'),before)
                with self.assertRaises(ValueError):
                    main(root,'1',True)
                (root/'train.csv').write_text('modified')
                with self.assertRaises(ValueError):
                    main(root,'1')
                (root/'train.csv').write_text('train')
                (pkg/'budget_models.py').write_text('modified')
                with self.assertRaises(ValueError):
                    main(root,'1')
                self.assertEqual(job.call_count,1)
