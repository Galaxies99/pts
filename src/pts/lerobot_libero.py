"""Strict, experiment-owned loader for the public H=50 LeRobot LIBERO policy."""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
from safetensors.torch import load_file
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05 import processor_pi05  # register checkpoint processor steps
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.env_processor import LiberoProcessorStep


class LeRobotLibero:
    def __init__(self, checkpoint, tokenizer, device='cuda'):
        self.checkpoint, self.tokenizer = Path(checkpoint), Path(tokenizer)
        manifest = json.loads(self.checkpoint.with_name(self.checkpoint.name + '.download.json').read_text())
        if manifest['status'] != 'verified':
            raise ValueError('checkpoint download has not passed hash verification')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
        cfg.device, cfg.compile_model, cfg.gradient_checkpointing = device, False, False
        if (cfg.chunk_size, cfg.max_action_dim) != (50, 32):
            raise ValueError('unexpected checkpoint action horizon/dimension')
        self.policy = PI05Policy(cfg).eval()
        # The upstream from_pretrained catches loading exceptions. This wrapper
        # fails closed so a randomly initialized policy can never enter a run.
        raw = load_file(self.checkpoint / 'model.safetensors')
        fixed = self.policy._fix_pytorch_state_dict_keys(raw, cfg)
        mapped = {k if k.startswith('model.') else 'model.' + k: v for k, v in fixed.items()}
        aliases = {}
        state = self.policy.state_dict(keep_vars=True)
        for key in state.keys() - mapped.keys():
            for other in state.keys() & mapped.keys():
                if state[key] is state[other]:
                    mapped[key] = mapped[other]
                    aliases[key] = other
                    break
        self.policy.load_state_dict(mapped, strict=True)
        del raw, fixed, mapped
        self.pre, self.post = make_pre_post_processors(cfg, str(self.checkpoint), preprocessor_overrides={
            'tokenizer_processor': {'tokenizer_name': str(self.tokenizer)},
            'device_processor': {'device': device}})
        self.env_processor = LiberoProcessorStep()
        self.device, self.cfg, self.generators = device, cfg, {}
        self.load_evidence = {'strict': True, 'tied_aliases': aliases, 'horizon': cfg.chunk_size,
                              'compile_model': False, 'dtype': cfg.dtype, 'device': device,
                              'checkpoint_revision': manifest['revision'], 'checkpoint_files': manifest['files'],
                              'tokenizer': json.loads((self.tokenizer / 'provenance.json').read_text())}

    def reset(self, session, seed):
        self.generators[session] = torch.Generator(device=self.device).manual_seed(seed)

    def preprocess(self, observation):
        # Preserve native 256x256 pixels until LeRobot's own resize. Its env
        # processor owns the 180-degree flip and quaternion conversion.
        batch = {}
        for raw, name in [('agentview_image', 'image'), ('robot0_eye_in_hand_image', 'image2')]:
            image = np.asarray(observation[raw])
            if image.shape != (256, 256, 3) or image.dtype != np.uint8:
                raise ValueError('expected native 256x256 RGB uint8')
            batch[f'observation.images.{name}'] = torch.from_numpy(image.copy()).permute(2, 0, 1).float()[None] / 255
        def tensor(key): return torch.as_tensor(np.asarray(observation[key]).copy(), dtype=torch.float32)[None]
        batch['observation.robot_state'] = {'eef': {'pos': tensor('robot0_eef_pos'), 'quat': tensor('robot0_eef_quat')},
                                            'gripper': {'qpos': tensor('robot0_gripper_qpos')}}
        batch = self.env_processor._process_observation(batch)
        batch['task'] = [observation['prompt']]
        return self.pre(batch)

    @torch.inference_mode()
    def predict(self, observation, decoder, session):
        batch = self.preprocess(observation)
        one = decoder == 'zero_noise_one_step'
        if decoder not in ('stochastic_10_step', 'zero_noise_one_step'):
            raise ValueError('unknown decoder')
        noise = (torch.zeros((1, 50, 32), device=self.device) if one else
                 torch.randn((1, 50, 32), device=self.device, generator=self.generators[session]))
        actions = self.policy.predict_action_chunk(batch, noise=noise, num_steps=1 if one else 10)
        result = self.post(actions)[0].detach().float().cpu().numpy()
        if result.shape != (50, 7) or not np.isfinite(result).all():
            raise ValueError('invalid policy prediction')
        return result


def synthetic_observation(case=0):
    image = np.arange(256*256*3, dtype=np.uint32).reshape(256, 256, 3)
    return {'agentview_image': ((image + case*41) % 256).astype(np.uint8),
            'robot0_eye_in_hand_image': ((image[::-1] * 3 + case*23) % 256).astype(np.uint8),
            'robot0_eef_pos': np.array([.1, -.2, .9]), 'robot0_eef_quat': np.array([0., 0., 0., 1.]),
            'robot0_gripper_qpos': np.array([.02, .02]), 'prompt': 'pick up the black bowl'}
