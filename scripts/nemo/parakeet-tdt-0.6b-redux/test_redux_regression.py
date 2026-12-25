import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file


path = Path(__file__).with_name('export_onnx.py')
spec = importlib.util.spec_from_file_location('redux_export', path)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class FakeModel:
    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return self.state


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReduxTests(unittest.TestCase):
    def test_decode_against_scalar_spec_and_padding(self):
        # Two rows and both padding patterns, with a group boundary at col 128.
        for n in (129, 131):
            rows = [[(r * 2 + c) % 3 for c in range(n)] for r in range(2)]
            packed = torch.zeros((2, (n + 4) // 5), dtype=torch.uint8)
            for r in range(2):
                for c in range(n):
                    packed[r, c // 5] += rows[r][c] * 3 ** (c % 5)
            scales = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            expected = torch.tensor([
                [(code - 1) * scales[r, c // 128].item()
                 for c, code in enumerate(row)]
                for r, row in enumerate(rows)
            ])
            actual = export.decode_ternary(packed, scales, n, 128)
            self.assertTrue(torch.equal(actual, expected))
            for value in (1, 2):
                altered = packed.clone()
                altered[:, -1] += value * sum(3 ** i for i in range(n % 5, 5))
                self.assertTrue(torch.equal(
                    export.decode_ternary(altered, scales, n, 128), expected))

    def test_mapping_and_rejections_preserve_files(self):
        name = 'encoder.layers.0.conv.pointwise_conv1'
        weight, bias = name + '.weight', name + '.bias'
        q, scales = name + '.qweight', name + '.scales'
        manifest = {
            'format': 'thrush-ternary-v2', 'quant': {'group_size': 128},
            'quantized_modules': [dict(name=name, in_features=6,
                                       out_features=2, as_conv1d=True)],
        }
        weights = {q: torch.zeros(2, 2, dtype=torch.uint8),
                   scales: torch.ones(2, 1), bias: torch.ones(2)}
        expected = {weight: torch.zeros(2, 6, 1), bias: torch.zeros(2)}
        result = export.redux_state_for(FakeModel(expected), weights, manifest)
        self.assertEqual(tuple(result[weight].shape), (2, 6, 1))
        self.assertTrue(torch.equal(result[bias], weights[bias]))

        cases = [
            ('conv target', weights, {**expected, weight: torch.zeros(2, 6, 2)},
             f'{weight} -> {weight}: 2D (2, 6) is not the trailing-unit 3D conv weight v3 has (2, 6, 2)'),
            ('dense shape', {**weights, bias: torch.ones(3)}, expected,
             f'{bias} -> {bias}: shape (3,), v3 has (2,)'),
            ('both packed and dense', {**weights, weight: torch.ones(2, 6)}, expected,
             f'{weight} is both packed and dense in the file'),
            ('stray packed', {**weights, 'stray.qweight': torch.zeros(1)}, expected,
             "packed tensors that ternary.json does not list: ['stray.qweight']"),
            ('missing packed', {scales: weights[scales], bias: weights[bias]}, expected,
             f"ternary.json names tensors that are not in the file: ['{q}']"),
            ('missing target', {q: weights[q], scales: weights[scales]}, expected,
             f"unexpected: [] (0); missing: ['{bias}'] (1)"),
            ('bad row bytes', {**weights, q: torch.zeros(2, 1, dtype=torch.uint8)}, expected,
             'row_bytes 1 != ceil(6/5)'),
            ('bad scales', {**weights, scales: torch.ones(2, 2)}, expected,
             'scales (2, 2) != (2, 1) for 2x6 in groups of 128'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for label, given, model, message in cases:
                with self.subTest(label=label):
                    data = tmp / 'input.safetensors'
                    targets = tmp / 'expected.safetensors'
                    rules = tmp / 'ternary.json'
                    save_file(given, data)
                    save_file(model, targets)
                    rules.write_text(json.dumps(manifest))
                    before = [digest(p) for p in (data, targets, rules)]
                    with self.assertRaises(SystemExit) as exc:
                        export.redux_state_for(FakeModel(load_file(targets)),
                                               load_file(data),
                                               export.read_ternary_spec(rules))
                    self.assertEqual(str(exc.exception), message)
                    self.assertEqual([digest(p) for p in (data, targets, rules)], before)
                    print(label, ':', str(exc.exception), '; sha256 unchanged')


class ArtifactAndWorkflowTests(unittest.TestCase):
    def test_pointwise_conv1d_to_matmul_preserves_outputs(self):
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper

        rng = np.random.default_rng(0)
        input_info = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2, 4])
        outputs = [
            helper.make_tensor_value_info('pointwise', TensorProto.FLOAT, [1, 3, 4]),
            helper.make_tensor_value_info('depthwise', TensorProto.FLOAT, [1, 2, 4]),
            helper.make_tensor_value_info('strided', TensorProto.FLOAT, [1, 3, 2]),
        ]
        nodes = [
            helper.make_node(
                'Conv', ['x', 'pointwise_weight', 'pointwise_bias'], ['pointwise'],
                name='pointwise_conv', kernel_shape=[1], strides=[1], pads=[0, 0],
            ),
            helper.make_node(
                'Conv', ['x', 'depthwise_weight'], ['depthwise'],
                name='depthwise_conv', kernel_shape=[3], strides=[1],
                pads=[1, 1], group=2,
            ),
            helper.make_node(
                'Conv', ['x', 'strided_weight'], ['strided'],
                name='strided_conv', kernel_shape=[1], strides=[2], pads=[0, 0],
            ),
        ]
        initializers = [
            numpy_helper.from_array(rng.standard_normal((3, 2, 1), dtype=np.float32),
                                    'pointwise_weight'),
            numpy_helper.from_array(rng.standard_normal(3, dtype=np.float32),
                                    'pointwise_bias'),
            numpy_helper.from_array(rng.standard_normal((2, 1, 3), dtype=np.float32),
                                    'depthwise_weight'),
            numpy_helper.from_array(rng.standard_normal((3, 2, 1), dtype=np.float32),
                                    'strided_weight'),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, 'pointwise_conv_test', [input_info], outputs, initializers),
            opset_imports=[helper.make_opsetid('', 17)],
        )
        onnx.checker.check_model(model)

        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / 'baseline.onnx'
            converted_path = Path(tmp) / 'converted.onnx'
            onnx.save(model, baseline_path)
            converted = export.replace_pointwise_conv1d_with_matmul(model)
            self.assertEqual(converted, 1)
            self.assertEqual(sum(node.op_type == 'Conv' for node in model.graph.node), 2)
            onnx.checker.check_model(model)
            onnx.save(model, converted_path)

            sample = rng.standard_normal((1, 2, 4), dtype=np.float32)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            baseline = ort.InferenceSession(
                str(baseline_path), sess_options=options,
                providers=['CPUExecutionProvider'],
            ).run(None, {'x': sample})
            actual = ort.InferenceSession(
                str(converted_path), sess_options=options,
                providers=['CPUExecutionProvider'],
            ).run(None, {'x': sample})
            for expected, result in zip(baseline, actual):
                np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_int2_preserves_ternary_matmul_blocks(self):
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        block_size = 128
        ternary = np.resize(np.array([-1, 0, 1], dtype=np.float32), 256)
        weight = np.column_stack(
            (0.75 * ternary, np.linspace(-0.9, 1.1, 256, dtype=np.float32))
        )
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node('MatMul', ['x', 'w'], ['y'])],
                'redux_int2_test',
                [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 256])],
                [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(weight, 'w')],
            ),
            opset_imports=[helper.make_opsetid('', 17)],
        )
        quantizer = MatMulNBitsQuantizer(
            model,
            bits=2,
            block_size=block_size,
            is_symmetric=False,
            op_types_to_quantize=('MatMul',),
        )
        quantizer.process()
        model = quantizer.model.model
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / 'baseline.onnx'
            exact_path = Path(tmp) / 'exact.onnx'
            onnx.save(model, baseline_path)
            export.replace_ternary_matmul_blocks(
                model, {'w': torch.from_numpy(weight)}, block_size, bits=2
            )
            onnx.checker.check_model(model)
            onnx.save(model, exact_path)
            sample = np.ones((1, 256), dtype=np.float32)
            baseline = ort.InferenceSession(
                str(baseline_path), providers=['CPUExecutionProvider']
            ).run(None, {'x': sample})[0]
            actual = ort.InferenceSession(
                str(exact_path), providers=['CPUExecutionProvider']
            ).run(None, {'x': sample})[0]
            np.testing.assert_allclose(actual[:, :1], sample @ weight[:, :1], atol=1e-6)
            np.testing.assert_allclose(actual[:, 1:], baseline[:, 1:], atol=1e-6)

    def test_int4_preserves_ternary_matmul_blocks(self):
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        block_size = 128
        ternary = np.resize(np.array([-1, 0, 1], dtype=np.float32), 1024)
        block_scales = np.array(
            [0.25, 1.75, 0.5, 2.0, 0.75, 1.25, 3.0, 0.125], dtype=np.float32
        )
        ternary_weight = np.concatenate(
            [
                block_scales[i] * ternary[i * block_size : (i + 1) * block_size]
                for i in range(len(block_scales))
            ]
        )
        weight = np.column_stack(
            (
                ternary_weight,
                np.linspace(-0.93, 1.12, 1024, dtype=np.float32),
            )
        )
        model = helper.make_model(
            helper.make_graph(
                [helper.make_node('MatMul', ['x', 'w'], ['y'])],
                'redux_int4_test',
                [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1024])],
                [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(weight, 'w')],
            ),
            opset_imports=[helper.make_opsetid('', 17)],
        )
        quantizer = MatMulNBitsQuantizer(
            model,
            bits=4,
            block_size=block_size,
            is_symmetric=False,
            op_types_to_quantize=('MatMul',),
        )
        quantizer.process()
        model = quantizer.model.model
        with tempfile.TemporaryDirectory() as tmp:
            baseline_path = Path(tmp) / 'baseline.onnx'
            exact_path = Path(tmp) / 'exact.onnx'
            onnx.save(model, baseline_path)
            export.replace_ternary_matmul_blocks(
                model, {'w': torch.from_numpy(weight)}, block_size
            )
            onnx.checker.check_model(model)
            onnx.save(model, exact_path)
            sample = np.ones((1, 1024), dtype=np.float32)
            baseline = ort.InferenceSession(
                str(baseline_path), providers=['CPUExecutionProvider']
            ).run(None, {'x': sample})[0]
            actual = ort.InferenceSession(
                str(exact_path), providers=['CPUExecutionProvider']
            ).run(None, {'x': sample})[0]
            expected_ternary = sample @ weight[:, :1]
            np.testing.assert_allclose(actual[:, :1], expected_ternary, atol=1e-6)
            np.testing.assert_allclose(actual[:, 1:], baseline[:, 1:], atol=1e-6)

    @unittest.skipUnless(os.environ.get('REDUX_ENCODER_INT8_ONNX'),
                         'set REDUX_ENCODER_INT8_ONNX to a generated encoder')
    def test_generated_encoder_metadata(self):
        import onnx
        model = onnx.load(os.environ['REDUX_ENCODER_INT8_ONNX'],
                          load_external_data=False)
        metadata = {p.key: p.value for p in model.metadata_props}
        self.assertIn('tdt', metadata['url'].lower())
        self.assertEqual(metadata['model_type'], 'EncDecRNNTBPEModel')
        self.assertLessEqual(model.ir_version, onnx.IR_VERSION)
        onnx_opsets = [p.version for p in model.opset_import if not p.domain]
        self.assertTrue(onnx_opsets)
        self.assertTrue(all(0 < v <= onnx.defs.onnx_opset_version()
                            for v in onnx_opsets))

    def test_redux_package_wiring(self):
        import yaml
        root = path.resolve().parents[3]
        workflow = root / '.github/workflows/export-nemo-parakeet-tdt-0.6b-redux.yaml'
        jobs = yaml.safe_load(workflow.read_text())['jobs']
        redux_job = jobs['export_redux']
        self.assertEqual(
            redux_job['strategy']['matrix']['precision'], ['fp32', 'int8', 'int4', 'int2']
        )
        export_step = next(s for s in redux_job['steps'] if s.get('name', '').startswith('Export and test'))
        self.assertIn('PRECISION=${{ matrix.precision }} ./run.sh', export_step['run'])
        move_command = next(
            line.strip()
            for line in export_step['run'].splitlines()
            if line.strip().startswith('mv -v *.onnx *.weights')
        )
        collect_step = next(s for s in redux_job['steps'] if s.get('name', '').startswith('Collect files'))
        upload_step = next(s for s in redux_job['steps'] if s.get('name', '').startswith('Upload'))
        self.assertEqual(upload_step['uses'], 'actions/upload-artifact@v4')
        self.assertEqual(upload_step['with']['compression-level'], 0)

        for other in ('export-nemo-parakeet-tdt.yaml', 'apk-vad-asr.yaml'):
            self.assertNotIn('fix-ci-1', (root / '.github/workflows' / other).read_text())
        self.assertNotIn(
            '      - fix-ci-1\n',
            (root / '.github/workflows/export-nemo-parakeet-tdt-0.6b-v2.yaml').read_text(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            export_dir = stage / 'scripts/nemo/parakeet-tdt-0.6b-redux'
            export_dir.mkdir(parents=True)
            exported_files = (
                'encoder.onnx encoder.weights decoder.onnx joiner.onnx '
                'encoder.int8.onnx encoder.int8.weights decoder.int8.onnx joiner.int8.onnx '
                'encoder.int4.onnx encoder.int4.weights encoder.int2.onnx encoder.int2.weights '
                'ort.config tokens.txt bpe.vocab en.wav de.wav fr.wav es.wav'
            )
            for filename in exported_files.split():
                (export_dir / filename).write_text('fixture\n')
            subprocess.run(
                ['bash', '-e', '-o', 'pipefail', '-c', f'cd {export_dir}; {move_command}'],
                cwd=stage,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self.assertTrue((stage / 'encoder.weights').is_file())

            files = (
                'encoder.onnx encoder.weights decoder.onnx joiner.onnx '
                'encoder.int8.onnx encoder.int8.weights decoder.int8.onnx joiner.int8.onnx '
                'encoder.int4.onnx encoder.int4.weights encoder.int2.onnx encoder.int2.weights '
                'ort.config tokens.txt bpe.vocab en.wav de.wav fr.wav es.wav'
            )
            for filename in files.split():
                (stage / filename).write_text('fixture\n')
            model_dir = stage / 'scripts/nemo/parakeet-tdt-0.6b-redux'
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / 'README.md').write_text('model card\n')

            expected = {
                'fp32': ('encoder.weights', 'decoder.onnx', 'joiner.onnx'),
                'int8': ('encoder.int8.weights', 'decoder.int8.onnx', 'joiner.int8.onnx'),
                'int4': ('encoder.int4.weights', 'decoder.onnx', 'joiner.onnx'),
                'int2': ('encoder.int2.weights', 'decoder.int8.onnx', 'joiner.int8.onnx'),
            }
            for precision, required_files in expected.items():
                command = collect_step['run'].replace('${{ matrix.precision }}', precision)
                subprocess.run(
                    ['bash', '-e', '-o', 'pipefail', '-c', command],
                    cwd=stage,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                package = stage / 'sherpa-onnx-nemo-parakeet-tdt-0.6b-redux'
                if precision != 'fp32':
                    package = stage / f'sherpa-onnx-nemo-parakeet-tdt-0.6b-redux-{precision}'
                for filename in required_files:
                    self.assertTrue((package / filename).is_file())
                self.assertEqual(len(list((package / 'test_wavs').glob('*.wav'))), 4)
                self.assertTrue(Path(str(package) + '.tar.bz2').is_file())

        publisher = next(s for s in jobs['publish_redux']['steps'] if s.get('name') == 'Publish to huggingface')
        command = publisher['with']['command']
        self.assertIn('sherpa-onnx-nemo-parakeet-tdt-0.6b-$version\n', command)
        self.assertIn('sherpa-onnx-nemo-parakeet-tdt-0.6b-$version-int8\n', command)
        self.assertIn('sherpa-onnx-nemo-parakeet-tdt-0.6b-$version-int4', command)
        self.assertIn('sherpa-onnx-nemo-parakeet-tdt-0.6b-$version-int2', command)
        release = next(s for s in jobs['publish_redux']['steps'] if s.get('name') == 'Release')
        self.assertEqual(release['with']['file'], './*.tar.bz2')
        self.assertTrue(release['with']['file_glob'])


if __name__ == '__main__':
    unittest.main()
