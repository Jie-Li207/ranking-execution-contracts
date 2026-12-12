"""Unit tests on in-memory fixtures; no service or paper measurements."""
import unittest
from pathlib import Path

import numpy as np

from controls import SemanticMatrix
from protocol import configs,trace_for
from verify import join_at


class ServiceControlsTest(unittest.TestCase):
    def test_dense_ties_and_swap_eviction(self):
        m=SemanticMatrix(4,3,np.array([99,30,7,63]))
        v=np.array([1.,0.,0.],dtype=np.float32)
        other=np.array([0.,1.,0.],dtype=np.float32)
        m.put(0,v)
        m.put(1,other)
        m.put(2,v)
        self.assertEqual(m.best(v,.95),2)
        m.drop(0)
        self.assertEqual(m.slots[2],0)
        self.assertEqual(m.best(v,.95),2)
        m.drop(2)
        self.assertIsNone(m.best(v,.95))
        self.assertEqual(m.best(other,.95),1)

    def test_zipf_uses_a_fixed_rank_mapping_for_all_schedules(self):
        c={'alpha':1.2}
        order=np.random.default_rng(20261030).permutation(19)
        ranks=np.arange(1,20)**(-1.2)
        for s in (20261031,20261032):
            expected=order[np.random.default_rng(s).choice(19,128,p=ranks/ranks.sum())]
            np.testing.assert_array_equal(trace_for(s,c,128,19),expected)

    def test_grids_are_complete(self):
        artifact=Path(__file__).resolve().parents[2]
        for e,scale,rows,policies in [('E10',10**6,12,5),('E12',10**5,6,9),
                                      ('E12',10**6,6,9),('E14',10**6,12,5),('E13b',10**7,4,5)]:
            grid,pol=configs(artifact,e,scale)
            self.assertEqual((len(grid),len(pol)),(rows,policies))
            self.assertEqual(len({r['name'] for r in grid}),rows)
            self.assertTrue(all(r['clients']==1 and r['join_slots']==1 and r['rho']==.5 and r['window']==1024 for r in grid))

    def test_join_reconstruction_uses_executed_epoch(self):
        ref={'offsets':np.array([0,0,2,5]),'revision_id':np.array([4,10,4,10,11]),
             'revision_value':np.array([1,1,2,1,2])}
        ids=np.array([[0,4,7],[4,10,9],[10,11,4]])
        epochs=np.array([0,1,2])
        np.testing.assert_array_equal(join_at(ids,epochs,ref,10,1),[[0,0,0],[1,1,0],[1,2,2]])
        ids[0,0]=10
        with self.assertRaises(ValueError):
            join_at(ids,epochs,ref,10,1)


if __name__=='__main__':
    unittest.main()
