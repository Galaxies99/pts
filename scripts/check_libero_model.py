"""Cold-process reproducibility and isolated decoder check for the H=50 model."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from pts.lerobot_libero import LeRobotLibero, synthetic_observation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    policy = LeRobotLibero(args.checkpoint, args.tokenizer)
    arrays, times = {}, {}
    for decoder in ('stochastic_10_step', 'zero_noise_one_step'):
        policy.reset('a', 1337)
        obs = synthetic_observation()
        started = time.monotonic()
        expected = [policy.predict(obs, decoder, 'a') for _ in range(2)]
        times[decoder] = time.monotonic()-started
        policy.reset('a', 1337); policy.reset('b', 555)
        for i, e in enumerate(expected):
            policy.predict(synthetic_observation(1), decoder, 'b')
            actual = policy.predict(obs, decoder, 'a')
            np.testing.assert_array_equal(actual, e)
            arrays[f'{decoder}_{i}'] = actual
    reference = args.output/'canary.npz'
    status = 'created'
    if reference.exists():
        with np.load(reference) as old:
            for key, value in arrays.items(): np.testing.assert_array_equal(value, old[key])
        status = 'matched'
    else:
        np.savez_compressed(reference, **arrays)
    evidence = dict(status=status, timings=times, canary_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(), **policy.load_evidence)
    (args.output/f'check_{time.time_ns()}.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(dict(status=status, timings=times, action_shape=[50,7])), flush=True)
