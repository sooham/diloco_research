"""Paper-sized configuration and small numerical fixtures; execution is opt-in."""
import copy
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from osp_gpu.algorithms import local_steps
from osp_gpu.config import configuration
from osp_gpu.corpus import prepare, validate_data
from osp_gpu.data import Stream
from osp_gpu.models import make_model, model_config
from osp_gpu.ownership import parameter_shapes
from osp_gpu.runtime import ProcessTraining
from osp_gpu.state import Worker
from osp_gpu.utils import file_hash


class PilotConfig(unittest.TestCase):
    def test_independent_attention_width(self):
        cfg = model_config(n_layer=3, n_embd=896, n_head=16, head_dim=64, vocab_size=32000, block_size=1024)
        shapes = parameter_shapes(cfg)
        self.assertEqual(shapes['blocks.0.qkv.weight'], [3072, 896])
        self.assertEqual(shapes['blocks.0.proj.weight'], [896, 1024])
        self.assertEqual(shapes['blocks.0.fc1.weight'], [4864, 896])
        self.assertEqual(shapes['blocks.0.fc2.weight'], [896, 2432])
        self.assertNotIn('blocks.0.fc1.bias', shapes)
        legacy = parameter_shapes({**cfg, 'activation': 'gelu', 'linear_bias': True})
        self.assertEqual(legacy['blocks.0.fc1.weight'], [3584, 896])
        self.assertEqual(legacy['blocks.0.fc1.bias'], [3584])
        with self.assertRaises(ValueError):
            model_config(head_dim=0)

    def test_invalid_execution_choices(self):
        for options in (dict(microbatch_size=0), dict(microbatch_size=17),
                        dict(gradient_backend='ddp'), dict(attention_backend='flash')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                configuration(**options)

    def test_sentencepiece_packing_context_and_identity(self):
        try:
            import sentencepiece as spm
        except ImportError:
            self.skipTest('SentencePiece is optional for byte corpora')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'text.txt'
            source.write_text(('A small tokenizer fixture. Numbers 123 and Unicode café.\n') * 200)
            prefix = str(root / 'fixture')
            spm.SentencePieceTrainer.train(input=str(source), model_prefix=prefix, vocab_size=40,
                hard_vocab_limit=False, minloglevel=2, num_threads=1, shuffle_input_sentence=False)
            model = root / 'fixture.model'
            tokenizer = spm.SentencePieceProcessor(model_file=str(model))
            cfg = {'source': 'local', 'format': 'text', 'tokenizer': {
                'type': 'sentencepiece', 'url': 'https://example.invalid/fixture.model',
                'sha256': file_hash(model), 'vocab_size': tokenizer.get_piece_size(), 'add_eos': True},
                'splits': {'train': {'files': [str(source)], 'max_documents': 100},
                           'monitor': {'files': [str(source)], 'offset': 100, 'max_documents': 100}}}
            with patch('osp_gpu.tokenization.urllib.request.urlopen', return_value=io.BytesIO(model.read_bytes())):
                manifest, _ = prepare(root / 'cache', cfg)
            self.assertEqual(manifest['dtype'], '<u2')
            ids = np.fromfile(root / 'cache/train.bin', dtype='<u2')
            self.assertEqual(int((ids == tokenizer.eos_id()).sum()), 100)
            self.assertEqual(len(ids), manifest['splits']['train']['tokens'])
            for context in (7, 17):
                stream = Stream('lm', 1, root / 'cache', model={'block_size': context},
                                dataset=cfg, num_workers=2, batch_size=2)
                x, y = stream.batch_for(0, 0)
                self.assertEqual(tuple(x.shape), (2, context))
                self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            changed = copy.deepcopy(cfg)
            changed['tokenizer']['add_eos'] = False
            with self.assertRaises(ValueError):
                validate_data(root / 'cache', changed)


@unittest.skipUnless(os.environ.get('OSP_RUN_MODEL_TESTS') == '1', 'model execution requires opt-in')
class PilotNumerics(unittest.TestCase):
    def test_accumulation_matches_full_batch_including_uneven_tail(self):
        torch.set_num_threads(2)
        for arm in ('R', 'O', 'D2', 'C2', 'A2'):
            with self.subTest(arm=arm):
                whole = configuration('residual', arm, workers=2, batch_size=7, microbatch_size=7)
                micro = {**whole, 'microbatch_size': 3}
                left, right = Worker(whole, 0), Worker(micro, 0)
                local_steps(left, Stream.from_config(whole), 0, whole['H'])
                local_steps(right, Stream.from_config(micro), 0, micro['H'])
                for name in left.params:
                    torch.testing.assert_close(left.params[name], right.params[name], atol=2e-7, rtol=2e-5)
                    if not whole['local_updates']:
                        torch.testing.assert_close(left.params[name].grad, right.params[name].grad, atol=2e-7, rtol=2e-5)

    def test_independent_heads_forward_backward(self):
        cfg = model_config(n_layer=2, n_embd=21, n_head=2, head_dim=16, block_size=9)
        model = make_model(cfg)
        logits = model(torch.arange(18).reshape(2, 9))
        self.assertEqual(tuple(logits.shape), (2, 9, 256))
        logits.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


@unittest.skipUnless(os.environ.get('OSP_RUN_CUDA_TESTS') == '1' and torch.cuda.device_count() >= 2,
                     'explicit opt-in and two GPUs required')
class PilotCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    def test_ddp_matches_manual_average_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            options = dict(kind='residual', arm='R', workers=2, batch_size=7, microbatch_size=3,
                           devices=['cuda:0', 'cuda:1'], transport='nccl', timeout=120)
            paths = {}
            for backend in ('manual', 'ddp'):
                paths[backend] = root / backend
                with ProcessTraining(**options, gradient_backend=backend) as train:
                    train.advance()
                    train.save(paths[backend], {})
                    if backend == 'ddp':
                        train.advance()
                        expected = train.state_hash()
            for rank in range(2):
                states = [torch.load(paths[b] / f'worker-{rank}.pt', weights_only=True, map_location='cpu')
                          for b in ('manual', 'ddp')]
                for name in states[0]['parameters']:
                    torch.testing.assert_close(states[0]['parameters'][name], states[1]['parameters'][name],
                                               atol=1e-6, rtol=1e-4)
            with ProcessTraining(**options, gradient_backend='ddp', checkpoint=paths['ddp']) as resumed:
                resumed.advance()
                self.assertEqual(expected, resumed.state_hash())

    def test_bfloat16_flash_all_families(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ('train', 'monitor'):
                (root / (split + '.txt')).write_text((split + ' flash attention fixture\n') * 1000)
            data = {'source': 'local', 'format': 'text', 'splits': {
                split: {'files': [str(root / (split + '.txt'))]} for split in ('train', 'monitor')}}
            prepare(root / 'cache', data)
            for arm in ('R', 'O', 'D2', 'C2', 'A2'):
                options = dict(kind='lm', arm=arm, workers=2, batch_size=3, microbatch_size=2,
                    model={'n_layer': 3, 'n_embd': 48, 'n_head': 2, 'head_dim': 64, 'block_size': 32},
                    dataset=data, data_root=root / 'cache', evaluation_segments=2, evaluation_batch_size=1,
                    precision='bfloat16', attention_backend='flash', devices=['cuda:0', 'cuda:1'],
                    transport='nccl', gradient_backend='ddp' if arm == 'R' else 'manual', timeout=120)
                if arm in ('O', 'C2', 'A2'):
                    options['assignment'] = {'strategy': 'explicit', 'block_holders': [[0, 1], [0], [1]]}
                with self.subTest(arm=arm), ProcessTraining(**options) as train:
                    train.advance()
                    result = train.evaluate('monitor')
                    self.assertTrue(np.isfinite(result['loss']))
                    inspection = train.inspect()
                    operands = sum(inspection[name]['stats']['collectives']['collective_operand_bytes']
                                   for name in train.cfg['workers'])
                    self.assertEqual(operands, train.cfg['nccl_training_operand_bytes_per_round'])
