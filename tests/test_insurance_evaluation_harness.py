import importlib.util
from pathlib import Path
import unittest

class EvaluationHarnessTests(unittest.TestCase):
    def test_normal_clarification_without_model_result_is_not_a_harness_failure(self):
        from evaluation import scoring as module



        result={'state':'WAITING_CLARIFICATION','modelResult':None,'answer':'请补充绑定版本'}
        self.assertEqual(module.literal_point_hints(['绑定版本','赔付'],result),[
            {'point':'绑定版本','literalInModelAnswer':False,'literalInFinal':True},
            {'point':'赔付','literalInModelAnswer':False,'literalInFinal':False}])
        self.assertEqual(result['state'],'WAITING_CLARIFICATION')
