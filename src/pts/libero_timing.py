"""Deterministic control-step latency and PTS rolling continuation for LIBERO."""
from dataclasses import dataclass
import math

import numpy as np

from pts.core import ActuatorBox, PTSConfig, PTSEngine
from pts.paths import IncrementPath


PAPER_BOX = {'positive': (2., 3., 3.), 'negative': (2., 3., 2.)}
LEDGER = {'execute': 0, 'initial_hold': 1, 'sync_wait': 2, 'async_overlap': 3, 'exhausted_hold': 4}


def paper_conditions():
    rows = []
    for group in ('zero_delay', 'paper_delay'):
        definitions = [('sync_1x', 'reference', 'sync', 'stochastic_10_step', 1.),
                       ('async_1x', 'reference', 'async', 'stochastic_10_step', 1.),
                       ('async_one_step_1x', 'reference', 'async', 'zero_noise_one_step', 1.)]
        for family, decoder in [('pts_k', 'stochastic_10_step'), ('pts', 'zero_noise_one_step')]:
            definitions += [(f'{family}_{rate:g}x', 'pts', 'async', decoder, rate) for rate in (1.5, 2., 2.5, 3.)]
        for name, method, mode, decoder, rate in definitions:
            delay = 0 if group == 'zero_delay' else 2 if decoder == 'zero_noise_one_step' else 3
            rows.append(dict(name=f'{group}__{name}', method=method, execution_mode=mode,
                             decoder=decoder, rate=rate, latency_steps=delay, controller_group=group,
                             input_limit=4., reference=f'{group}__sync_1x',
                             matched_reference=f'{group}__'+('async_one_step_1x' if decoder=='zero_noise_one_step' else 'async_1x')))
    return rows


class PaperExecutor:
    """Compute from the captured observation; deliver after exactly d sim steps.

    The host may block on inference. Only this deterministic ledger advances
    simulation, so GPU contention never changes the experimental delay.
    """
    def __init__(self, condition):
        self.condition = condition
        self.delay = int(condition['latency_steps'])
        if self.delay < 0 or self.delay != condition['latency_steps']:
            raise ValueError('latency must be a nonnegative integer number of control steps')
        if condition['execution_mode'] not in ('sync', 'async'):
            raise ValueError('unknown execution mode')
        self.engine = PTSEngine(PTSConfig(replan_steps=8, rate_cap=condition['rate'], latency_steps=self.delay,
                                         gripper_min_steps=2, gripper_max_steps=12, gripper_speed_threshold=.02),
                                ActuatorBox(**PAPER_BOX), initial_gripper=-1.)
        self.step_index = 0
        self.pending = None
        self.requests = []
        self.acceptances = []

    def _accept(self):
        due, token, raw, request = self.pending
        assert due == self.step_index
        actions = np.clip(np.asarray(raw, dtype=np.float64), -1., 1.)
        actions[:, 6] = np.sign(actions[:, 6])
        consumed = self.engine.accept(token, IncrementPath(actions))
        event = dict(request_index=request['index'], observation_step=request['observation_step'],
                     arrival_step=self.step_index, entry_progress=consumed,
                     consumed_at_observation=token.consumed_at_observation,
                     consumed_at_arrival=self.engine.total_consumed)
        assert consumed == event['consumed_at_arrival']-event['consumed_at_observation']
        self.acceptances.append(event)
        self.pending = None
        return event

    def step(self, observation, predict, gripper_speed):
        accepted = None
        request = None
        raw = None
        if self.pending is not None and self.pending[0] == self.step_index:
            accepted = self._accept()
        if self.engine.request_due:
            assert self.pending is None
            token = self.engine.begin_request()
            raw = np.asarray(predict(observation))
            if raw.shape != (50, 7) or not np.isfinite(raw).all():
                raise ValueError('invalid H=50 prediction')
            request = dict(index=len(self.requests), observation_step=self.step_index,
                           request_step=self.step_index, scheduled_arrival_step=self.step_index+self.delay,
                           consumed_at_observation=token.consumed_at_observation)
            self.requests.append(request)
            self.pending = (self.step_index+self.delay, token, raw, request)
            if self.delay == 0:
                accepted = self._accept()
        before = self.engine.total_consumed
        waiting = self.pending is not None
        sync_hold = waiting and self.condition['execution_mode'] == 'sync'
        if sync_hold:
            action = np.r_[np.zeros(6), self.engine.last_gripper]
            start = end = self.engine.position
            rate = 0.
            window = False
            reason = 'sync_wait'
            self.engine.tick += 1
        else:
            command = self.engine.step(gripper_speed=gripper_speed)
            action = np.r_[command.arm, command.gripper]
            start, end, rate, window, reason = command.start, command.end, command.rate, command.gripper_window, command.reason
        if self.engine.path is None:
            phase = 'initial_hold'
        elif sync_hold:
            phase = 'sync_wait'
        elif rate == 0:
            phase = 'exhausted_hold'
        elif waiting:
            phase = 'async_overlap'
        else:
            phase = 'execute'
        remaining = self.engine.path.horizon-start if self.engine.path is not None else 0.
        next_rate = rate+self.engine.config.rate_grid
        actuator = (rate > 0 and next_rate <= min(self.engine.config.rate_cap, remaining)+1e-9 and
                    not self.engine.box.connected_feasible(self.engine.path, start, next_rate))
        cap = self.engine.feasibility_cap
        detail = dict(control_step=self.step_index, ledger=phase, ledger_code=LEDGER[phase],
                      start=start, end=end, rate=rate, consumed_before=before,
                      consumed_after=self.engine.total_consumed, pending=waiting, gripper=window,
                      actuator=bool(actuator), latency=cap<self.engine.config.rate_cap,
                      tail=remaining<self.engine.config.rate_cap, reason=reason,
                      feasibility_cap=cap if math.isfinite(cap) else None)
        assert self.engine.total_consumed-before == rate
        self.step_index += 1
        assert self.engine.tick == self.step_index
        return action, detail, request, accepted, raw
