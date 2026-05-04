import itertools
import logging
import math
import random
import time
import uuid
import numpy as np
from core.common import Behavior, TaskAssignment
from core.predictor import AccType, Predictor
from core.exceptions import ExecutorException
from core.predict import OnlineKalmanForecaster

ACC_CONVERSION = {'CPU': 'CPU', 'GPU_AMPERE': 'GPU', 'VPU': 'VPU', 'GPU_PASCAL': 'FPGA'}


class PIDScaler:
    def __init__(self, Kp, Ki, Kd, dt, integral_limit=100.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.integral = 0
        self.last_error = 0
        self.integral_limit = integral_limit

    def compute(self, target, current):
        error = target - current
        self.integral += error * self.dt
        
        # Anti-Windup
        limit = 500
        self.integral = max(min(self.integral, limit), -limit)
        
        P = self.Kp * error
        I = self.Ki * self.integral
        D = self.Kd * (error - self.last_error) / self.dt
        
        self.last_error = error
        return P + I + D


class Executor:
    def __init__(self, isi, task_assignment, logging_level, n_qos_levels=1,
                 behavior=Behavior.BESTEFFORT, runtimes=None, variant_runtimes=None,
                 variant_loadtimes=None, max_acc_per_type=0, simulator=None,
                 configured_max_batch_size=None):
        self.log = logging.getLogger(__name__)
        self.log.setLevel(logging_level)
        self.logging_level = logging_level

        self.id = uuid.uuid4().hex
        self.isi = isi
        self.n_qos_levels = n_qos_levels
        self.predictors = {}
        self.num_predictor_types = np.zeros(4 * n_qos_levels)
        self.max_acc_per_type = max_acc_per_type
        self.assigned_requests = {}
        self.iterator = itertools.cycle(self.predictors)
        self.behavior = behavior
        job_sched_algos = {'random': 1, 'round_robin': 2, 'eft_fifo': 3,
                           'lft_fifo': 4, 'infaas': 5, 'canary_routing': 6, 'proposed': 7}
        self.task_assignment = TaskAssignment(job_sched_algos[task_assignment])
        self.runtimes = runtimes

        self.variant_runtimes = variant_runtimes
        self.variant_loadtimes = variant_loadtimes
        self.variant_ratios = {}
        self.variant_accuracies = {}

        self.model_variants = {}
        self.variants_for_this_executor = []

        self.configured_max_batch_size = configured_max_batch_size

        # Mapping from model variant to percentage of requests to send to that variant
        self.canary_routing_table = {}

        self.simulator = simulator

        self.model = OnlineKalmanForecaster(
            seasonal_period=11,
            num_harmonics=1,
            num_exog=1,
            q_level=1e-3,
            q_slope=1e-4,
            q_season=1e-4,
            q_beta=1e-6,
            r_var=0.25,
        )
        self.interval_time = 100
        self.period_interval_end_time = 0
        self.num_requests_per_interval = 0
        self.model_can_predict = False
        self.one_step_predict = None
        self.threshold = 0
        
        # Khởi tạo thuật toán PIDScaler
        self.pid_scaler = PIDScaler(Kp=0.1, Ki=0.01, Kd=0.05, dt=1.0)


    def add_predictor(self, acc_type=AccType.GPU, qos_level=0, variant_name=None):
        profiled_latencies = self.variant_runtimes[acc_type.value]
        profiled_ratios = self.variant_ratios[acc_type.value] if self.variant_ratios else {}
        
        if variant_name is None:
            min_accuracy = 100.0
            for candidate in self.model_variants[self.isi]:
                candidate_accuracy = self.variant_accuracies[(self.isi, candidate)]
                if candidate_accuracy < min_accuracy:
                    min_accuracy = candidate_accuracy
                    variant_name = candidate
                    
        
        
        profiled_accuracy = self.variant_accuracies[(self.isi, variant_name)]

        # Determine predictor ID before creating the predictor
        predictor_id = None
        if self.simulator.enable_failures:
            acc_type_name = AccType(acc_type.value).name
            if acc_type_name == 'GPU':
                acc_type_name = 'GPU_AMPERE'
            elif acc_type_name == 'FPGA':
                acc_type_name = 'GPU_PASCAL'
            
            available_ids = self.simulator.available_predictor_ids[acc_type_name]
            assigned_ids = self.simulator.assigned_predictor_ids[acc_type_name]
            
            # Find an ID that's available but not yet assigned
            for pid in available_ids:
                if pid not in assigned_ids:
                    # Use this predictor ID
                    predictor_id = pid
                    assigned_ids.append(pid)
                    self.log.debug(f'[Time: {self.simulator.clock}] Assigned predictor ID {pid} from pool for {acc_type_name}')
                    break
            
            if predictor_id is None:
                self.log.warning(f'[Time: {self.simulator.clock}] No available predictor ID in pool for {acc_type_name}, using random UUID')
        
        # Create predictor with the assigned or generated ID
        predictor = Predictor(logging_level=self.logging_level, acc_type=acc_type.value,
                              qos_level=qos_level, profiled_accuracy=profiled_accuracy,
                              profiled_latencies=profiled_latencies, variant_name=variant_name,
                              executor=self, simulator=self.simulator,
                              configured_max_batch_size=self.configured_max_batch_size,
                              predictor_id=predictor_id, variant_ratios=profiled_ratios)
        
        self.predictors[predictor.id] = predictor
        self.num_predictor_types[acc_type.value-1 + qos_level*4] += 1
        self.iterator = itertools.cycle(self.predictors)

        # Set the predictor's next scheduled failure time if failures are enabled
        if self.simulator.enable_failures and predictor_id is not None:
            self.simulator.set_predictor_next_failure_time(predictor.id)

        return predictor.id


    def set_runtimes(self, runtimes=None):
        self.runtimes = runtimes

    
    def set_loadtimes(self, loadtimes=None):
        self.loadtimes = loadtimes

    
    def set_model_variants(self, model_variants={}):
        self.model_variants = model_variants
        self.variants_for_this_executor = model_variants[self.isi]


    def set_variant_accuracies(self, accuracies=None):
        self.variant_accuracies = accuracies

    
    def set_variant_runtimes(self, runtimes=None):
        self.variant_runtimes = runtimes

    
    def set_variant_loadtimes(self, loadtimes=None):
        self.variant_loadtimes = loadtimes

    
    def set_ratios(self, ratios=None):
        self.variant_ratios = ratios

    
    def remove_predictor_by_id(self, id):
        if id in self.predictors:
            predictor = self.predictors[id]
            predictor_type = predictor.acc_type
            predictor_qos = predictor.qos_level
            
            # If failures are enabled, return the predictor ID to the pool
            if self.simulator.enable_failures:
                acc_type_name = AccType(predictor_type).name
                if acc_type_name == 'GPU':
                    acc_type_name = 'GPU_AMPERE'
                elif acc_type_name == 'FPGA':
                    acc_type_name = 'GPU_PASCAL'
                
                assigned_ids = self.simulator.assigned_predictor_ids[acc_type_name]
                if id in assigned_ids:
                    assigned_ids.remove(id)
                    self.log.debug(f'[Time: {self.simulator.clock}] Returned predictor ID {id} to pool for {acc_type_name}')
            
            self.num_predictor_types[predictor_type-1 + predictor_qos*4] -= 1
            del self.predictors[id]
            self.iterator = itertools.cycle(self.predictors)
            return True
        else:
            return False

    
    def remove_predictor_by_type(self, acc_type, qos_level=0):
        ''' If predictor of given type exists, remove it and return True.
            Otherwise, return False.
            Note: This will NOT remove failed predictors - they must stay in the
            system until they recover.
        '''
        for id in self.predictors:
            predictor = self.predictors[id]
            predictor_type = predictor.acc_type
            predictor_qos = predictor.qos_level
            
            # Skip failed predictors - they should remain until recovery
            if predictor.is_failed:
                self.log.debug(f'[Time: {self.simulator.clock}] Skipping removal of failed predictor {id} - it will recover')
                continue
            
            if acc_type == predictor_type and qos_level == predictor_qos:
                # If failures are enabled, return the predictor ID to the pool
                if self.simulator.enable_failures:
                    acc_type_name = AccType(predictor_type).name
                    if acc_type_name == 'GPU':
                        acc_type_name = 'GPU_AMPERE'
                    elif acc_type_name == 'FPGA':
                        acc_type_name = 'GPU_PASCAL'
                    
                    assigned_ids = self.simulator.assigned_predictor_ids[acc_type_name]
                    if id in assigned_ids:
                        assigned_ids.remove(id)
                        self.log.debug(f'[Time: {self.simulator.clock}] Returned predictor ID {id} to pool for {acc_type_name}')
                
                self.num_predictor_types[predictor_type-1 + predictor_qos*4] -= 1
                del self.predictors[id]
                self.iterator = itertools.cycle(self.predictors)
                return True
        return False


    def process_request(self, event, clock, runtimes):
        if len(self.predictors) == 0:
            self.add_predictor()
            
        qos_met = True

        # Step 1: load balance

        # filter out predictors that match the request's QoS level
        filtered_predictors = list(filter(lambda key: self.predictors[key].qos_level >= event.qos_level, self.predictors))
        
        if len(filtered_predictors) == 0:
            qos_met = False
            self.log.debug(f'[Time: {self.simulator.clock}] No predictors found for QoS level {event.qos_level} for request of {event.desc}')
            if self.behavior == Behavior.BESTEFFORT:
                # choose from any QoS level
                filtered_predictors = list(self.predictors.keys())

        if self.task_assignment == TaskAssignment.RANDOM:
            predictor = self.predictors[random.choice(filtered_predictors)]
        elif self.task_assignment == TaskAssignment.EARLIEST_FINISH_TIME or self.task_assignment == TaskAssignment.LATEST_FINISH_TIME:
            finish_times = []
            for key in filtered_predictors:
                candidate = self.predictors[key]
                potential_runtime = candidate.profiled_latencies[(event.desc, candidate.variant_name, 1)]
                self.log.debug(f'[Time: {self.simulator.clock}] busy till: {candidate.busy_till}, potential runtime: {potential_runtime}')
                if candidate.busy:
                    finish_time = candidate.busy_till + potential_runtime
                else:
                    finish_time = clock + potential_runtime

                # finish_time has to be within the request's deadline
                if finish_time > clock + event.deadline:
                    # set it to an invalid value
                    if self.task_assignment == TaskAssignment.EARLIEST_FINISH_TIME:
                        finish_time = np.inf
                    elif self.task_assignment == TaskAssignment.LATEST_FINISH_TIME:
                        finish_time = -1
                finish_times.append(finish_time)
            self.log.debug('filtered_predictors: {}'.format(filtered_predictors))
            self.log.debug('finish_times: {}'.format(finish_times))
            if self.task_assignment == TaskAssignment.EARLIEST_FINISH_TIME:
                idx = finish_times.index(min(finish_times))
            elif self.task_assignment == TaskAssignment.LATEST_FINISH_TIME:
                idx = finish_times.index(max(finish_times))
            self.log.debug('idx: {}'.format(idx))
            predictor = self.predictors[filtered_predictors[idx]]
            self.log.debug('filtered_predictors[idx]: {}'.format(filtered_predictors[idx]))
            self.log.debug('predictor: {}'.format(predictor))

        elif self.task_assignment == TaskAssignment.CANARY:
            predictor = None

            selected = random.choices(list(self.canary_routing_table.keys()),
                                    weights=list(self.canary_routing_table.values()),
                                    k=1)[0]
            (acc_type_unconvered, variant_name) = selected
            acc_type_converted = ACC_CONVERSION[acc_type_unconvered]
            selected = (acc_type_converted, variant_name)

            variants_dict = dict(filter(lambda x: (AccType(x[1].acc_type).name, x[1].variant_name) == selected,
                                        self.predictors.items()))
            variants = list(variants_dict.keys())

            if len(variants) == 0:
                # Instead of forcefully adding a predictor here, we should fail
                # this request instead
                self.simulator.bump_failed_request_stats(event)
                return

            self.log.debug(f'Variants: {variants}')
            selected_predictor_id = random.choice(variants)
            self.log.debug(f'Selected predictor id: {selected_predictor_id}')
            selected_predictor = self.predictors[selected_predictor_id]
            self.log.debug(f'Selected predictor: {selected_predictor}')
            predictor = selected_predictor


        elif self.task_assignment == TaskAssignment.INFAAS:
            accuracy_filtered_predictors = list(filter(lambda key: self.predictors[key].profiled_accuracy >= event.accuracy, self.predictors))
            predictor = None
            infaas_candidates = []
            not_found_reason = 'None'
            # There is atleast one predictor that matches the accuracy requirement of the request
            if len(accuracy_filtered_predictors) > 0:
                # If there is any predictor that can meet request
                for key in accuracy_filtered_predictors:
                    _predictor = self.predictors[key]
                    
                    
                    self.log.debug(f'[Time: {self.simulator.clock}] infaas predictor profiled latencies: {_predictor.profiled_latencies}')
                    peak_throughput = math.floor(1000 /  _predictor.profiled_latencies[(event.desc, 
                                                    event.qos_level)])
                    queued_requests = len(_predictor.request_dict)

                    self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                    self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    if peak_throughput > queued_requests:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        infaas_candidates.append(_predictor)
                    else:
                        continue
                
                # We have now found a list of candidate predictors that match both accuracy
                # and deadline of the request, sorted by load
                infaas_candidates.sort(key=lambda x: x.load)

                if len(infaas_candidates) > 0:
                    # Select the least loaded candidate
                    predictor = infaas_candidates[0]
                    self.log.debug(f'[Time: {self.simulator.clock}] found')
                else:
                    # There is no candidate that meets deadline
                    not_found_reason = 'latency_not_met'
                    self.log.debug(f'[Time: {self.simulator.clock}] not found')
            else:
                # There is no predictor that even matches the accuracy requirement of the request
                not_found_reason = 'accuracy_not_met'
                self.log.debug(f'[Time: {self.simulator.clock}] not found')
            
            # No predictor has been found yet, either because accuracy not met or deadline not met
            if predictor is None:
                # Now we try to find an inactive model variant that can meet accuracy+deadline
                isi_name = event.desc
                inactive_candidates = {}
                checked_variants = set(map(lambda key: self.predictors[key].variant_name, self.predictors))
                self.log.debug(f'[Time: {self.simulator.clock}] checked variants: {checked_variants}')
                # time.sleep(1)

                for model_variant in self.model_variants[isi_name]:
                    # If we already checked for this variant
                    if model_variant in checked_variants:
                        continue
                    else:
                        for acc_type in AccType:
                            predictor_type = acc_type.value
                            runtime = self.variant_runtimes[predictor_type][(isi_name, model_variant, batch_size)]

                            self.log.debug(f'[Time: {self.simulator.clock}] infaas, runtime: {runtime}, deadline: {event.deadline}')

                            largest_batch_size = self.get_largest_batch_size(model_variant=model_variant, acc_type=acc_type.value)

                            if math.isinf(runtime) or largest_batch_size == 0:
                                self.log.debug(f'[Time: {self.simulator.clock}] largest_batch_size: {largest_batch_size}, runtime: {runtime}')
                                continue
                            
                            loadtime = self.variant_loadtimes[(isi_name, model_variant)]
                            total_time = runtime + loadtime

                            if total_time < event.deadline:
                                inactive_candidates[(model_variant, acc_type)] = total_time
                self.log.debug(f'[Time: {self.simulator.clock}] inactive candidates: {inactive_candidates}')

                for candidate in inactive_candidates:
                    model_variant, acc_type = candidate

                    if self.num_predictor_types[acc_type.value-1 + event.qos_level*4] < self.max_acc_per_type:
                        predictor_id = self.add_predictor(acc_type=acc_type, variant_name=model_variant)
                        predictor = self.predictors[predictor_id]
                        self.log.debug(f'Predictor {predictor} added from inactive variants')
                        break

            # (Line 8) If we still cannot find one, we try to serve with the closest
            # possible accuracy and/or deadline
            if predictor is None:
                self.log.debug('No predictor found from inactive variants either')
                closest_acc_candidates = sorted(self.predictors, key=lambda x: abs(self.predictors[x].profiled_accuracy - event.accuracy))

                for candidate in closest_acc_candidates:
                    _predictor = self.predictors[candidate]
                    variant_name = _predictor.variant_name
                    acc_type = _predictor.acc_type

                    runtime = self.variant_runtimes[acc_type][(isi_name, variant_name, batch_size)]

                    peak_throughput = math.floor(1000 /  _predictor.profiled_latencies[(event.desc, 
                                                    _predictor.variant_name, batch_size)])
                    queued_requests = len(_predictor.request_dict)

                    self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                    self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    if peak_throughput > queued_requests and runtime <= event.deadline:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        predictor = _predictor
                        self.log.debug(f'[Time: {self.simulator.clock}] closest predictor {predictor} found')
                        break
                    else:
                        continue
            
        elif self.task_assignment == TaskAssignment.PROPOSED:
            # accuracy_filtered_predictors = list(filter(lambda key: self.predictors[key].profiled_accuracy >= event.accuracy, self.predictors))
            # predictor = None
            # proposed_candidates = []
            # not_found_reason = 'None'
            # if len(accuracy_filtered_predictors) > 0:
            #     for key in accuracy_filtered_predictors:
            #         _predictor = self.predictors[key]
            #         if _predictor.is_failed:
            #             continue
            #         if _predictor.busy:
            #             continue
            #         self.log.debug(f'[Time: {self.simulator.clock}] proposed predictor profiled latencies: {_predictor.profiled_latencies}')
            #         peak_throughput = math.floor(1000 /  _predictor.profiled_latencies[(event.desc, 
            #                                         event.qos_level)])
            #         queued_requests = len(_predictor.request_dict)
                    
            #         success_rate = _predictor.get_success_rate()
            #         score = success_rate * peak_throughput
            #         print(f'success_rate: {success_rate}, peak_throughput: {peak_throughput}, score: {score}')
            #         time.sleep(1)

            #         self.log.debug(f'[Time: {self.simulator.clock}] Predictor {_predictor.id}: Throughput: {peak_throughput}, '
            #                       f'Success rate: {success_rate:.3f}, Score: {score:.3f}')
            #         self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    
            #         if peak_throughput > queued_requests:
            #             _predictor.proposed_score = score
            #             proposed_candidates.append(_predictor)
            #         else:
            #             continue
                
            #     if len(proposed_candidates) > 0:
            #         scores = [p.proposed_score for p in proposed_candidates]
            #         predictor = random.choices(proposed_candidates, weights=scores, k=1)[0]
            #         self.log.debug(f'[Time: {self.simulator.clock}] found predictor {predictor.id} with score: {predictor.proposed_score:.3f}')
            #     else:
            #         not_found_reason = 'latency_not_met'
            #         self.log.debug(f'[Time: {self.simulator.clock}] not found')
            accuracy_filtered_predictors = list(filter(lambda key: self.predictors[key].profiled_accuracy >= event.accuracy, self.predictors))
            predictor = None
            infaas_candidates = []
            not_found_reason = 'None'
            # There is atleast one predictor that matches the accuracy requirement of the request
            if len(accuracy_filtered_predictors) > 0:
                # If there is any predictor that can meet request
                for key in accuracy_filtered_predictors:
                    _predictor = self.predictors[key]
                    self.log.debug(f'[Time: {self.simulator.clock}] infaas predictor profiled latencies: {_predictor.profiled_latencies}')
                    peak_throughput = math.floor(1000 /  _predictor.profiled_latencies[(event.desc, 
                                                    event.qos_level)])
                    queued_requests = len(_predictor.request_dict)

                    self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                    self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    if peak_throughput > queued_requests:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        infaas_candidates.append(_predictor)
                    else:
                        continue
                
                # We have now found a list of candidate predictors that match both accuracy
                # and deadline of the request, sorted by load
                infaas_candidates.sort(key=lambda x: x.load)

                if len(infaas_candidates) > 0:
                    # Select the least loaded candidate
                    predictor = infaas_candidates[0]
                    self.log.debug(f'[Time: {self.simulator.clock}] found')
              
            else:
                # There is no predictor that even matches the accuracy requirement of the request
                not_found_reason = 'accuracy_not_met'
                self.log.debug(f'[Time: {self.simulator.clock}] not found')
            
            # No predictor has been found yet, either because accuracy not met or deadline not met
            if predictor is None:
                # Now we try to find an inactive model variant that can meet accuracy+deadline
                isi_name = event.desc
                inactive_candidates = {}
                checked_variants = set(map(lambda key: self.predictors[key].variant_name, self.predictors))
                self.log.debug(f'[Time: {self.simulator.clock}] checked variants: {checked_variants}')
                # time.sleep(1)

                for model_variant in self.model_variants[isi_name]:
                    # If we already checked for this variant
                    if model_variant in checked_variants:
                        continue
                    else:
                        for acc_type in AccType:
                            predictor_type = acc_type.value
                            runtime = self.variant_runtimes[predictor_type][(isi_name, model_variant, batch_size)]

                            self.log.debug(f'[Time: {self.simulator.clock}] infaas, runtime: {runtime}, deadline: {event.deadline}')

                            largest_batch_size = self.get_largest_batch_size(model_variant=model_variant, acc_type=acc_type.value)

                            if math.isinf(runtime) or largest_batch_size == 0:
                                self.log.debug(f'[Time: {self.simulator.clock}] largest_batch_size: {largest_batch_size}, runtime: {runtime}')
                                continue
                            
                            loadtime = self.variant_loadtimes[(isi_name, model_variant)]
                            total_time = runtime + loadtime

                            if total_time < event.deadline:
                                inactive_candidates[(model_variant, acc_type)] = total_time
                self.log.debug(f'[Time: {self.simulator.clock}] inactive candidates: {inactive_candidates}')

                for candidate in inactive_candidates:
                    model_variant, acc_type = candidate

                    if self.num_predictor_types[acc_type.value-1 + event.qos_level*4] < self.max_acc_per_type:
                        predictor_id = self.add_predictor(acc_type=acc_type, variant_name=model_variant)
                        predictor = self.predictors[predictor_id]
                        self.log.debug(f'Predictor {predictor} added from inactive variants')
                        break

            # (Line 8) If we still cannot find one, we try to serve with the closest
            # possible accuracy and/or deadline
            if predictor is None:
                self.log.debug('No predictor found from inactive variants either')
                closest_acc_candidates = sorted(self.predictors, key=lambda x: abs(self.predictors[x].profiled_accuracy - event.accuracy))

                for candidate in closest_acc_candidates:
                    _predictor = self.predictors[candidate]
                    variant_name = _predictor.variant_name
                    acc_type = _predictor.acc_type

                    runtime = self.variant_runtimes[acc_type][(isi_name, variant_name, batch_size)]

                    peak_throughput = math.floor(1000 /  _predictor.profiled_latencies[(event.desc, 
                                                    _predictor.variant_name, batch_size)])
                    queued_requests = len(_predictor.request_dict)

                    self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                    self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    if peak_throughput > queued_requests and runtime <= event.deadline:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        predictor = _predictor
                        self.log.debug(f'[Time: {self.simulator.clock}] closest predictor {predictor} found')
                        break
                    else:
                        continue
            
        if predictor is None:
            # No predictor, there is literally nothing that can be done at this point except to drop request
            self.log.debug(f'[Time: {self.simulator.clock}] No predictor available whatsoever')
            assigned = None
            qos_met = False
            return assigned, qos_met, 0

        else:
            # Predictor has been found, assign request to it

            # At this point, the variable 'predictor' should indicate which predictor has been
            # selected by one of the heuristics above

            # Step 2: read up runtime based on the predictor type selected
            batch_size = 1
            runtime = self.variant_runtimes[predictor.acc_type][(event.desc, predictor.variant_name, batch_size)]
            event.runtime = runtime

            # Step 3: assign to predictor selected
            assigned = predictor.assign_request(event, clock)
            accuracy = predictor.profiled_accuracy
            if assigned is not None:
                self.assigned_requests[event.id] = predictor
            else:
                self.log.debug(f'[Time: {self.simulator.clock}] WARN: Request id {event.id} for {event.desc} could not be assigned to any predictor. (Time: {clock})')

            return assigned, qos_met, accuracy
    

    def trigger_infaas_upscaling(self):
        self.log.debug(f'[Time: {self.simulator.clock}] infaas upscaling triggered')
        batch_size = 1
        for key in self.predictors:
            predictor = self.predictors[key]
            peak_throughput = 1000 / self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
            queued_requests = len(predictor.request_dict)

            infaas_slack = self.simulator.infaas_slack

            if math.floor(peak_throughput * infaas_slack) > queued_requests:
                # no need for scaling
                self.log.debug(f'[Time: {self.simulator.clock}] no need for scaling')
            else:
                self.log.debug(f'[Time: {self.simulator.clock}] INFaaS autoscaling triggered at predictor {predictor.id}, '
                             f'executor {self.isi}')
                self.log.debug(f'[Time: {self.simulator.clock}] floor(peak_throughput * infaas_slack): {(math.floor(peak_throughput * infaas_slack))}')
                self.log.debug(f'[Time: {self.simulator.clock}] queued requests: {queued_requests}')

                # Now we have two options: (1) replication, (2) upgrading to meet SLO
                # Calculate the cost for both and choose the cheaper option

                # Option 1: Replication
                incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
                self.log.debug(f'[Time: {self.simulator.clock}] incoming load: {incoming_load}')
                replicas_needed = math.ceil(incoming_load / (peak_throughput * infaas_slack))

                # Option 2: Upgrade
                # We might not upgrade to a model variant with higher accuracy, but we
                # could upgrade to a different accelerator type with higher throughput
                cpu_peak_throughput = self.variant_runtimes[AccType.CPU.value][(self.isi, predictor.variant_name, batch_size)]
                gpu_peak_throughput = self.variant_runtimes[AccType.GPU.value][(self.isi, predictor.variant_name, batch_size)]
                vpu_peak_throughput = self.variant_runtimes[AccType.VPU.value][(self.isi, predictor.variant_name, batch_size)]
                fpga_peak_throughput = self.variant_runtimes[AccType.FPGA.value][(self.isi, predictor.variant_name, batch_size)]
                
                cpu_needed = math.ceil(incoming_load / (cpu_peak_throughput * infaas_slack))
                gpu_needed = math.ceil(incoming_load / (gpu_peak_throughput * infaas_slack))
                vpu_needed = math.ceil(incoming_load / (vpu_peak_throughput * infaas_slack))
                fpga_needed = math.ceil(incoming_load / (fpga_peak_throughput * infaas_slack))

                cpu_available = self.simulator.available_predictors[0]
                gpu_available = self.simulator.available_predictors[1]
                vpu_available = self.simulator.available_predictors[2]
                fpga_available = self.simulator.available_predictors[3]

                if cpu_available == 0:
                    cpu_needed = math.inf
                if gpu_available == 0:
                    gpu_needed = math.inf
                if vpu_available == 0:
                    vpu_needed = math.inf
                if fpga_available == 0:
                    fpga_needed = math.inf

                # From INFaaS:
                # Each worker runs a model-autoscaler that approximates ILP as follows:
                # (a) Identify whether the constraints are in
                # danger of being violated,
                
                # (b) Consider two strategies, replicate
                # or upgrade/downgrade, to satisfy the constraints,

                # (c) Compute the objective for each of these scaling actions 
                # and pick the one that minimizes the objective cost function

                upgrade_needed = min([cpu_needed, gpu_needed, vpu_needed, fpga_needed])

                if upgrade_needed <= replicas_needed:
                    type_needed = [cpu_needed, gpu_needed, vpu_needed, fpga_needed].index(upgrade_needed)

                    self.log.debug(f'[Time: {self.simulator.clock}] upgrade needed: {upgrade_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] type needed: {type_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                    while self.simulator.available_predictors[type_needed] > 0 and upgrade_needed > 0:
                        self.add_predictor(acc_type=AccType(type_needed+1))
                        upgrade_needed -= 1
                        self.simulator.available_predictors[type_needed] -= 1
                    self.log.debug(f'upgrade needed: {upgrade_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    return
                else:
                    # add 'replicas_needed' predictors of type 'predictor.acc_type' or as many as possible
                    type_needed = predictor.acc_type
                    self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {replicas_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] type needed: {type_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                    while self.simulator.available_predictors[type_needed] > 0 and replicas_needed > 0:
                        self.add_predictor(acc_type=type_needed)
                        replicas_needed -= 1
                        self.simulator.available_predictors[type_needed] -= 1
                    self.log.debug(f'replicas needed: {replicas_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    return

    
    def trigger_infaas_v2_upscaling(self):
        # # From the INFaaS paper:
        # # Each worker runs a model-autoscaler that approximates ILP as follows:
        # # (a) Identify whether the constraints are in
        # # danger of being violated,
        
        # # (b) Consider two strategies, replicate
        # # or upgrade/downgrade, to satisfy the constraints,

        # # (c) Compute the objective for each of these scaling actions 
        # # and pick the one that minimizes the objective cost function

        self.log.debug('infaas v2 upscaling triggered')
        infaas_slack = self.simulator.infaas_slack

        incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
        total_peak_throughput = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_infaas_batch_size()
            if batch_size == 0:
                runtime = math.inf
                peak_throughput = 0
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
                peak_throughput = predictor.get_largest_batch_size() * 1000 / runtime
            total_peak_throughput += peak_throughput


        if math.floor(total_peak_throughput * infaas_slack) >= incoming_load:
            self.log.debug(f'[Time: {self.simulator.clock}] no need for upscaling, incoming load: {incoming_load}')
            return

        predictors_to_add = []
        predictors_to_remove = []
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_infaas_batch_size()
            if batch_size == 0:
                runtime = math.inf
                peak_throughput = 0
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
                peak_throughput = predictor.get_largest_batch_size() * 1000 / runtime
            queued_requests = len(predictor.request_dict)

            self.log.debug(f'[Time: {self.simulator.clock}] INFaaS autoscaling triggered at predictor {predictor.id}, '
                            f'executor {self.isi}')
            self.log.debug(f'[Time: {self.simulator.clock}] peak_throughput: {peak_throughput}')
            self.log.debug(f'[Time: {self.simulator.clock}] floor(peak_throughput * infaas_slack): {(math.floor(peak_throughput * infaas_slack))}')
            self.log.debug(f'[Time: {self.simulator.clock}] queued requests: {queued_requests}')

            # First we consider batch size increase, which costs 0 to change
            # Technically it is an upgrade, but we can increase it first and
            # see if anything still needs to be changed
            for batch_size in self.simulator.allowed_batch_sizes:
                if batch_size > predictor.get_largest_batch_size():
                    break
                else:
                    predictor.set_infaas_batch_size(batch_size)
            
            old_predictor_throughput = peak_throughput
            peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime
            predictor_peak_throughput = peak_throughput

            total_peak_throughput = total_peak_throughput - old_predictor_throughput + predictor_peak_throughput

            # Now we have two options: (1) replication, (2) upgrading to meet SLO

            # For option 1 and 2, calculate the cost for both and choose the cheaper option

            # Option 1: Replication
            incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
            self.log.debug(f'incoming load: {incoming_load}')
            if peak_throughput == 0:
                replicas_needed = math.inf
            else:
                replicas_needed = math.ceil(incoming_load / (peak_throughput * infaas_slack))

            # Replicating this given predictor will have as much cost as the
            # cost of this predictor, i.e., the accuracy drop of this predictor

            self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {replicas_needed}, accuracy drop of '
                            f'this variant: {predictor.get_infaas_cost()}')
            # The cost for all replicas of this predictor is the same
            cost_replication = predictor.get_infaas_cost() * replicas_needed
            self.log.debug(f'[Time: {self.simulator.clock}] total cost of replication: {cost_replication}')

            # Option 2: Upgrade
            # Upgrade could also mean upgrading to a higher batch size,
            # or upgrading to a model variant with different/higher accuracy

            # Option 2a: Change to a different model variant
            # Option 2b: Change to a different hardware accelerator and make multiple copies

            # Consider the different model variants
            # Based on Section 4.2.2, "Scaling up algorithm", it seems we have to
            # run (2b) for every model variant of this model family that can meet
            # SLO and support a higher throughput than the currently running variant
            # We calculate the cost_upgrade for each of these variants, then take
            # the minimum cost_upgrade and compare that with cost_replication, to take
            # the appropriate action

            model_variants = dict(filter(lambda x: x[0][0]==self.isi, predictor.profiled_latencies.items()))
            self.log.debug(f'self.isi: {self.isi}, model_variants: {model_variants}')
            cost_upgrade = np.inf
            upgrade_needed = None
            type_needed = None
            selected_variant = None
            for model_variant in model_variants:
                variant_name = model_variant[1]
                batch_size = model_variant[2]

                cpu_peak_throughput = self.variant_runtimes[AccType.CPU.value][(self.isi, variant_name, batch_size)]
                gpu_peak_throughput = self.variant_runtimes[AccType.GPU.value][(self.isi, variant_name, batch_size)]
                vpu_peak_throughput = self.variant_runtimes[AccType.VPU.value][(self.isi, variant_name, batch_size)]
                fpga_peak_throughput = self.variant_runtimes[AccType.FPGA.value][(self.isi, variant_name, batch_size)]
                
                cpu_needed = math.ceil(incoming_load / (cpu_peak_throughput * infaas_slack))
                gpu_needed = math.ceil(incoming_load / (gpu_peak_throughput * infaas_slack))
                vpu_needed = math.ceil(incoming_load / (vpu_peak_throughput * infaas_slack))
                fpga_needed = math.ceil(incoming_load / (fpga_peak_throughput * infaas_slack))

                cpu_available = self.simulator.available_predictors[0]
                gpu_available = self.simulator.available_predictors[1]
                vpu_available = self.simulator.available_predictors[2]
                fpga_available = self.simulator.available_predictors[3]

                if cpu_available == 0:
                    cpu_needed = math.inf
                if gpu_available == 0:
                    gpu_needed = math.inf
                if vpu_available == 0:
                    vpu_needed = math.inf
                if fpga_available == 0:
                    fpga_needed = math.inf

                upgrade_needed_variant = min([cpu_needed, gpu_needed, vpu_needed, fpga_needed])
                type_needed_variant = [cpu_needed, gpu_needed, vpu_needed, fpga_needed].index(upgrade_needed_variant)
                cost_upgrade_variant = self.model_variant_infaas_cost(variant_name) * upgrade_needed_variant
                self.log.debug(f'[Time: {self.simulator.clock}] variant: {model_variant}, upgrade_needed_variant: {upgrade_needed_variant},' 
                                f' type_needed_variant: {type_needed_variant}, cost per instance: '
                                f'{self.model_variant_infaas_cost(variant_name)}')

                if cost_upgrade_variant < cost_upgrade:
                    cost_upgrade = cost_upgrade_variant
                    upgrade_needed = upgrade_needed_variant
                    type_needed = type_needed_variant
                    selected_variant = variant_name
            if type_needed is None:
                continue
            self.log.debug(f'[Time: {self.simulator.clock}] selected variant for upgrade: {selected_variant}, cost '
                            f'of upgrade: {cost_upgrade}')

            self.log.debug(f'[Time: {self.simulator.clock}] upgrade of type {type_needed} needed: {upgrade_needed},'
                            f'accuracy drop of this variant: {predictor.get_infaas_cost()}')
            self.log.debug(f'[Time: {self.simulator.clock}] total cost of upgrade: {cost_upgrade}')

            if cost_upgrade <= cost_replication:
                self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                while self.simulator.available_predictors[type_needed] > 0 and upgrade_needed > 0:
                    self.add_predictor(acc_type=AccType(type_needed+1), variant_name=selected_variant)
                    upgrade_needed -= 1
                    self.simulator.available_predictors[type_needed] -= 1
                    print(f'infaas upgraded predictor of type: {type_needed}, available predictors: {self.simulator.available_predictors}')
                self.log.debug(f'[Time: {self.simulator.clock}] upgrade needed: {upgrade_needed}')
                self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                return
            else:
                # add 'replicas_needed' predictors of type 'predictor.acc_type' or as many as possible
                type_needed = predictor.acc_type - 1
                self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {replicas_needed}')
                self.log.debug(f'[Time: {self.simulator.clock}] type needed: {type_needed}')
                self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                while self.simulator.available_predictors[type_needed] > 0 and replicas_needed > 0:
                    self.add_predictor(acc_type=AccType(type_needed+1))
                    replicas_needed -= 1
                    self.simulator.available_predictors[type_needed] -= 1
                    print(f'infaas replicated predictor of type: {type_needed}, available predictors: {self.simulator.available_predictors}')
                self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {upgrade_needed}')
                self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                return
        
        # We can't remove predictors inside the above loop since it will
        # change the size of the loop
        for id in predictors_to_remove:
            predictor_type = self.predictors[id].acc_type
            removed = self.remove_predictor_by_id(id)
            if removed:
                self.simulator.available_predictors[predictor_type-1] += 1

        for tuple in predictors_to_add:
            acc_type, variant_name = tuple
            self.add_predictor(acc_type=acc_type, variant_name=variant_name)
            self.simulator.available_predictors[acc_type.value-1] -= 1

        self.log.debug(f'[Time: {self.simulator.clock}] predictors_to_add: {predictors_to_add}')
        self.log.debug(f'[Time: {self.simulator.clock}] predictors_to_remove: {predictors_to_remove}')
        
        return
                
    
    def trigger_infaas_v3_upscaling(self):
        # # From the INFaaS paper:
        # # Each worker runs a model-autoscaler that approximates ILP as follows:
        # # (a) Identify whether the constraints are in
        # # danger of being violated,
        
        # # (b) Consider two strategies, replicate
        # # or upgrade/downgrade, to satisfy the constraints,

        # # (c) Compute the objective for each of these scaling actions 
        # # and pick the one that minimizes the objective cost function

        self.log.debug('infaas v2 upscaling triggered')

        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_infaas_batch_size()
            if batch_size == 0:
                runtime = math.inf
                peak_throughput = 0
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
                peak_throughput = batch_size * 1000 / runtime
            queued_requests = len(predictor.request_dict)

            infaas_slack = self.simulator.infaas_slack

            if math.floor(peak_throughput * infaas_slack) >= queued_requests:
                # no need for scaling
                self.log.debug(f'[Time: {self.simulator.clock}] no need for upscaling, queued_requests: {queued_requests}')
            else:
                self.log.debug(f'[Time: {self.simulator.clock}] INFaaS autoscaling triggered at predictor {predictor.id}, '
                             f'executor {self.isi}')
                self.log.debug(f'[Time: {self.simulator.clock}] peak_throughput: {peak_throughput}')
                self.log.debug(f'[Time: {self.simulator.clock}] floor(peak_throughput * infaas_slack): {(math.floor(peak_throughput * infaas_slack))}')
                self.log.debug(f'[Time: {self.simulator.clock}] queued requests: {queued_requests}')

                # First we consider batch size increase, which costs 0 to change
                # Technically it is an upgrade, but we can increase it first and
                # see if anything still needs to be changed
                for batch_size in self.simulator.allowed_batch_sizes:
                    if batch_size > predictor.get_largest_batch_size():
                        break
                    else:
                        predictor.set_infaas_batch_size(batch_size)
                
                peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime

                # Now we have two options: (1) replication, (2) upgrading to meet SLO
                # Calculate the cost for both and choose the cheaper option

                # Option 1: Replication
                incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
                self.log.debug(f'[Time: {self.simulator.clock}] incoming load: {incoming_load}')
                if peak_throughput == 0:
                    replicas_needed = math.inf
                else:
                    replicas_needed = math.ceil(incoming_load / (peak_throughput * infaas_slack))

                # Replicating this given predictor will have as much cost as the
                # cost of this predictor, i.e., the accuracy drop of this predictor

                self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {replicas_needed}, accuracy drop of '
                             f'this variant: {predictor.get_infaas_cost()}')
                # The cost for all replicas of this predictor is the same
                cost_replication = predictor.get_infaas_cost() * replicas_needed
                self.log.debug(f'[Time: {self.simulator.clock}] total cost of replication: {cost_replication}')

                # Option 2: Upgrade
                # Upgrade could also mean upgrading to a higher batch size,
                # or upgrading to a model variant with different/higher accuracy

                # Option 2a: Change to a different model variant
                # Option 2b: Change to a different hardware accelerator and make multiple copies

                # Consider the different model variants
                # Based on Section 4.2.2, "Scaling up algorithm", it seems we have to
                # run (2b) for every model variant of this model family that can meet
                # SLO and support a higher throughput than the currently running variant
                # We calculate the cost_upgrade for each of these variants, then take
                # the minimum cost_upgrade and compare that with cost_replication, to take
                # the appropriate action

                model_variants = dict(filter(lambda x: x[0][0]==self.isi, predictor.profiled_latencies.items()))
                self.log.debug(f'[Time: {self.simulator.clock}] self.isi: {self.isi}, model_variants: {model_variants}')
                cost_upgrade = np.inf
                upgrade_needed = None
                type_needed = None
                selected_variant = None
                for model_variant in model_variants:
                    variant_name = model_variant[1]
                    batch_size = model_variant[2]

                    cpu_peak_throughput = self.variant_runtimes[AccType.CPU.value][(self.isi, variant_name, batch_size)]
                    gpu_peak_throughput = self.variant_runtimes[AccType.GPU.value][(self.isi, variant_name, batch_size)]
                    vpu_peak_throughput = self.variant_runtimes[AccType.VPU.value][(self.isi, variant_name, batch_size)]
                    fpga_peak_throughput = self.variant_runtimes[AccType.FPGA.value][(self.isi, variant_name, batch_size)]
                    
                    cpu_needed = math.ceil(incoming_load / (cpu_peak_throughput * infaas_slack))
                    gpu_needed = math.ceil(incoming_load / (gpu_peak_throughput * infaas_slack))
                    vpu_needed = math.ceil(incoming_load / (vpu_peak_throughput * infaas_slack))
                    fpga_needed = math.ceil(incoming_load / (fpga_peak_throughput * infaas_slack))

                    cpu_available = self.simulator.available_predictors[0]
                    gpu_available = self.simulator.available_predictors[1]
                    vpu_available = self.simulator.available_predictors[2]
                    fpga_available = self.simulator.available_predictors[3]

                    if cpu_available == 0:
                        cpu_needed = math.inf
                    if gpu_available == 0:
                        gpu_needed = math.inf
                    if vpu_available == 0:
                        vpu_needed = math.inf
                    if fpga_available == 0:
                        fpga_needed = math.inf

                    upgrade_needed_variant = min([cpu_needed, gpu_needed, vpu_needed, fpga_needed])
                    type_needed_variant = [cpu_needed, gpu_needed, vpu_needed, fpga_needed].index(upgrade_needed_variant)
                    cost_upgrade_variant = self.model_variant_infaas_cost(variant_name) * upgrade_needed_variant
                    self.log.debug(f'[Time: {self.simulator.clock}] variant: {model_variant}, upgrade_needed_variant: {upgrade_needed_variant},' 
                                 f' type_needed_variant: {type_needed_variant}, cost per instance: '
                                 f'{self.model_variant_infaas_cost(variant_name)}')

                    if cost_upgrade_variant < cost_upgrade:
                        cost_upgrade = cost_upgrade_variant
                        upgrade_needed = upgrade_needed_variant
                        type_needed = type_needed_variant
                        selected_variant = variant_name
                if type_needed is None:
                    continue
                self.log.debug(f'[Time: {self.simulator.clock}] selected variant for upgrade: {selected_variant}, cost '
                              f'of upgrade: {cost_upgrade}')

                self.log.debug(f'[Time: {self.simulator.clock}] upgrade of type {type_needed} needed: {upgrade_needed},'
                             f'accuracy drop of this variant: {predictor.get_infaas_cost()}')
                self.log.debug(f'[Time: {self.simulator.clock}] total cost of upgrade: {cost_upgrade}')

                if cost_upgrade <= cost_replication:
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                    while self.simulator.available_predictors[type_needed] > 0 and upgrade_needed > 0:
                        self.add_predictor(acc_type=AccType(type_needed+1), variant_name=selected_variant)
                        upgrade_needed -= 1
                        self.simulator.available_predictors[type_needed] -= 1
                        print(f'infaas upgraded predictor of type: {type_needed}, available predictors: {self.simulator.available_predictors}')
                    self.log.debug(f'upgrade needed: {upgrade_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    return
                else:
                    # add 'replicas_needed' predictors of type 'predictor.acc_type' or as many as possible
                    type_needed = predictor.acc_type - 1
                    self.log.debug(f'[Time: {self.simulator.clock}] replicas needed: {replicas_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] type needed: {type_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    # add 'upgrade_needed' predictors of type 'type_needed' or as many as possible
                    while self.simulator.available_predictors[type_needed] > 0 and replicas_needed > 0:
                        self.add_predictor(acc_type=AccType(type_needed+1))
                        replicas_needed -= 1
                        self.simulator.available_predictors[type_needed] -= 1
                        print(f'infaas replicated predictor of type: {type_needed}, available predictors: {self.simulator.available_predictors}')
                    self.log.debug(f'replicas needed: {upgrade_needed}')
                    self.log.debug(f'[Time: {self.simulator.clock}] available predictors left: {self.simulator.available_predictors[type_needed]}')
                    return
        return

    
    def trigger_infaas_downscaling(self):
        self.log.error(f'[Time: {self.simulator.clock}] infaas v1 downscaling not implemented, use v2')
    

    def trigger_infaas_v2_downscaling(self):
        self.log.debug('infaas v2 downscaling triggered')
        infaas_slack = self.simulator.infaas_slack

        # First find the total load and the capacity of the system
        total_peak_throughput = 0
        total_queued_requests = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_infaas_batch_size()
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
            
            predictor_peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime
            total_peak_throughput += predictor_peak_throughput

            queued_requests = len(predictor.request_dict)
            total_queued_requests += queued_requests
        
        # Now see if any predictors can be removed or downgraded
        predictors_to_remove = []
        predictors_to_add = []
        for key in self.predictors:
            predictor = self.predictors[key]
            
            # Skip failed predictors - they should not be removed during downscaling
            # They will recover and become available again
            if predictor.is_failed:
                self.log.debug(f'[Time: {self.simulator.clock}] Skipping failed predictor {predictor.id} in downscaling - it will recover')
                continue
            
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
            
            predictor_peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime

            # Two options, (i) removing, (ii) downgrading

            # (i) Removing: If load can be met after removing this predictor
            new_throughput = total_peak_throughput - predictor_peak_throughput
            if new_throughput * infaas_slack > total_queued_requests:
                # remove this predictor
                predictors_to_remove.append(predictor.id)
                total_peak_throughput = new_throughput
                continue

            # (ii) Downgrading: Consider downgrade options
            downgraded = False

            # We could downgrade to smaller batch size, or running on different hardware

            incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]

            # First consider downgrading accuracy
            # If throughput improves by downgrading accuracy, downgrade
            self.log.debug(f'[Time: {self.simulator.clock}] self.variant_accuracies: {self.variant_accuracies}')
            executor_name = self.isi
            available_variants = list(filter(lambda x: x[0] == executor_name, self.variant_accuracies))
            self.log.debug(f'[Time: {self.simulator.clock}] available_variants: {available_variants}')

            max_accuracy = 0
            min_accuracy = math.inf
            min_accuracy_variant = None
            for availabe_variant in available_variants:
                max_accuracy = max(max_accuracy, self.variant_accuracies[availabe_variant])
                if self.variant_accuracies[availabe_variant] < min_accuracy:
                    min_accuracy = self.variant_accuracies[availabe_variant]
                    min_accuracy_variant = availabe_variant

            variant_throughputs = {}
            variant_costs = {}
            variant_throughput_gaps = {}
            for availabe_variant in available_variants:
                (isi, availabe_variant_name) = availabe_variant
                batch_size = self.get_largest_batch_size(availabe_variant_name, predictor.acc_type)
                if batch_size == 0:
                    variant_latency = math.inf
                    variant_throughput = 0
                else:
                    variant_latency = self.variant_runtimes[predictor.acc_type][(isi, availabe_variant_name, batch_size)]
                    variant_throughput = batch_size * 1000 / variant_latency

                variant_throughputs[availabe_variant] = variant_throughput
                accuracy_drop = max_accuracy - self.variant_accuracies[availabe_variant]
                variant_costs[availabe_variant] = accuracy_drop

                proposed_throughput = total_peak_throughput - predictor_peak_throughput + variant_throughput
                proposed_throughput_gap = max(0, incoming_load - proposed_throughput * infaas_slack * self.simulator.infaas_downscale_slack)
                variant_throughput_gaps[availabe_variant] = proposed_throughput_gap
            self.log.debug(f'[Time: {self.simulator.clock}] variant_throughputs: {variant_throughputs}')
            self.log.debug(f'[Time: {self.simulator.clock}] variant_costs: {variant_costs}')
            self.log.debug(f'[Time: {self.simulator.clock}] variant_throughput_gaps: {variant_throughput_gaps}')

            # Go through all variants of this, if there is one that can meet throughput, select that,
            # otherwise, select the one with least accuracy (highest throughput)
            selected_variant = None
            least_cost_found = math.inf
            
            # If there is no variant that can meet throughput, select one with least accuracy (highest throuhgput)
            if selected_variant is None:
                selected_variant = min_accuracy_variant
            
            (isi, selected_variant_name) = selected_variant
            if selected_variant_name != predictor.variant_name:
                predictors_to_remove.append(predictor.id)
                predictors_to_add.append((AccType(predictor.acc_type), selected_variant_name))
                old_throughput = total_peak_throughput
                total_peak_throughput = total_peak_throughput - predictor_peak_throughput + variant_throughputs[selected_variant]
                new_accuracy = self.variant_accuracies[selected_variant]
                old_accuracy = self.variant_accuracies[(self.isi, predictor.variant_name)]
                self.log.debug(f'[Time: {self.simulator.clock}] Found a variant with lower accuracy to replace one with higher accuracy, '
                               f'new (accuracy, variant): ({new_accuracy},{selected_variant_name}), '
                               f'old (accuracy, variant: ({old_accuracy},{predictor.variant_name}), '
                               f'old peak throughput: {old_throughput}, new peak throughput: {total_peak_throughput}')
                continue
            else:
                self.log.debug(f'[Time: {self.simulator.clock}] Already running variant with lowest accuracy, checking other options for downgrading..')


            if total_peak_throughput * infaas_slack * self.simulator.infaas_downscale_slack <= incoming_load:
                self.log.debug(f'[Time: {self.simulator.clock}] no need to downscale')
                return
            
            # Then consider downgrading to smaller batch size, going in increasing order
            for batch_size in self.simulator.allowed_batch_sizes:
                if batch_size > predictor.get_largest_batch_size():
                    break

                batch_peak_throughput = batch_size * 1000 / runtime
                new_throughput = total_peak_throughput - predictor_peak_throughput + batch_peak_throughput
                if new_throughput * infaas_slack > total_queued_requests:
                    predictor.set_infaas_batch_size(batch_size)
                    total_peak_throughput = new_throughput
                    downgraded = True
                    break
            
            # If we have already downgraded, no need to consider second option
            # for downgrading
            if downgraded:
                continue

            # Now consider running on different hardware
            if predictor.acc_type == AccType.CPU or predictor.acc_type == AccType.VPU:
                # It cannot be downgraded further as CPU/VPU are the slowest
                continue
            else:
                # We are running on GPU or FPGA (in our setting, FPGA is also GPU)
                # If CPU or VPU is available, and load can be supported through that,
                # downgrade
                cpu_available = self.simulator.available_predictors[0]
                vpu_available = self.simulator.available_predictors[2]

                if self.get_largest_batch_size(predictor.variant_name, 'CPU') == 0:
                    continue

                if cpu_available > 0 or vpu_available > 0:
                    if predictor.get_largest_batch_size() == 0:
                        cpu_peak_throughput = 0
                    else:
                        cpu_peak_throughput = self.variant_runtimes[AccType.CPU.value][(self.isi,
                                                    predictor.variant_name,
                                                    predictor.get_infaas_batch_size())]
                    new_throughput = total_peak_throughput - predictor_peak_throughput + cpu_peak_throughput

                    if new_throughput * infaas_slack > total_queued_requests:
                        self.log.debug(f'[Time: {self.simulator.clock}] removing gpu/fpga predictor and adding cpu/vpu predictor'
                              f' for {predictor.executor.isi}')
                        total_peak_throughput = new_throughput
                        # remove this predictor
                        predictors_to_remove.append(predictor.id)
                        # add a CPU or VPU predictor, whichever is available
                        if cpu_available > 0:
                            predictors_to_add.append((AccType.CPU, predictor.variant_name))
                        elif vpu_available > 0:
                            predictors_to_add.append((AccType.VPU, predictor.variant_name))
                        else:
                            self.log.error(f'[Time: {self.simulator.clock}] infaas_v2_downscaling: neither CPU nor VPU is available!')
                            time.sleep(1)
        
        # We can't add/remove predictors inside the above loop since it will
        # change the size of the loop
        for id in predictors_to_remove:
            predictor_type = self.predictors[id].acc_type
            removed = self.remove_predictor_by_id(id)
            if removed:
                self.simulator.available_predictors[predictor_type-1] += 1

        for tuple in predictors_to_add:
            acc_type, variant_name = tuple
            self.add_predictor(acc_type=acc_type, variant_name=variant_name)
            self.simulator.available_predictors[acc_type.value-1] -= 1

        return
    

    def trigger_infaas_v3_downscaling(self):
        self.log.debug(f'[Time: {self.simulator.clock}] infaas v2 downscaling triggered')
        infaas_slack = self.simulator.infaas_slack

        # First find the total load and the capacity of the system
        total_peak_throughput = 0
        total_queued_requests = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_infaas_batch_size()
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
            
            predictor_peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime
            total_peak_throughput += predictor_peak_throughput

            queued_requests = len(predictor.request_dict)
            total_queued_requests += queued_requests
        
        # Now see if any predictors can be removed or downgraded
        predictors_to_remove = []
        predictors_to_add = []
        for key in self.predictors:
            predictor = self.predictors[key]
            
            # Skip failed predictors - they should not be removed during downscaling
            # They will recover and become available again
            if predictor.is_failed:
                self.log.debug(f'[Time: {self.simulator.clock}] Skipping failed predictor {predictor.id} in downscaling - it will recover')
                continue
            
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
            
            predictor_peak_throughput = predictor.get_infaas_batch_size() * 1000 / runtime

            # Two options, (i) removing, (ii) downgrading

            # (i) Removing: If load can be met after removing this predictor
            new_throughput = total_peak_throughput - predictor_peak_throughput
            if new_throughput * infaas_slack > total_queued_requests:
                # remove this predictor
                predictors_to_remove.append(predictor.id)
                total_peak_throughput = new_throughput
                continue

            # (ii) Downgrading: Consider downgrade options
            downgraded = False

            # We could downgrade to smaller batch size, or running on different hardware
            
            # First consider smaller batch sizes, going in increasing order
            for batch_size in self.simulator.allowed_batch_sizes:
                if batch_size > predictor.get_largest_batch_size():
                    break

                batch_peak_throughput = batch_size * 1000 / runtime
                new_throughput = total_peak_throughput - predictor_peak_throughput + batch_peak_throughput
                if new_throughput * infaas_slack > total_queued_requests:
                    predictor.set_infaas_batch_size(batch_size)
                    total_peak_throughput = new_throughput
                    downgraded = True
                    break
            
            # If we have already downgraded, no need to consider second option
            # for downgrading
            if downgraded:
                continue

            # Now consider running on different hardware
            if predictor.acc_type == AccType.CPU or predictor.acc_type == AccType.VPU:
                # It cannot be downgraded further as CPU/VPU are the slowest
                continue
            else:
                # We are running on GPU or FPGA (in our setting, FPGA is also GPU)
                # If CPU or VPU is available, and load can be supported through that,
                # downgrade
                cpu_available = self.simulator.available_predictors[0]
                vpu_available = self.simulator.available_predictors[2]

                if self.get_largest_batch_size(predictor.variant_name, 'CPU') == 0:
                    continue

                if cpu_available > 0 or vpu_available > 0:
                    cpu_peak_throughput = self.variant_runtimes[AccType.CPU.value][(self.isi,
                                                predictor.variant_name,
                                                predictor.get_infaas_batch_size())]
                    new_throughput = total_peak_throughput - predictor_peak_throughput + cpu_peak_throughput

                    if new_throughput * infaas_slack > total_queued_requests:
                        self.log.debug(f'[Time: {self.simulator.clock}] removing gpu/fpga predictor and adding cpu/vpu predictor'
                              f' for {predictor.executor.isi}')
                        total_peak_throughput = new_throughput
                        # remove this predictor
                        predictors_to_remove.append(predictor.id)
                        # add a CPU or VPU predictor, whichever is available
                        if cpu_available > 0:
                            predictors_to_add.append((AccType.CPU, predictor.variant_name))
                        elif vpu_available > 0:
                            predictors_to_add.append((AccType.VPU, predictor.variant_name))
                        else:
                            self.log.error(f'[Time: {self.simulator.clock}] infaas_v2_downscaling: neither CPU nor VPU is available!')
                            time.sleep(1)
        
        # We can't add/remove predictors inside the above loop since it will
        # change the size of the loop
        for id in predictors_to_remove:
            self.remove_predictor_by_id(id)

        for tuple in predictors_to_add:
            acc_type, variant_name = tuple
            self.add_predictor(acc_type=acc_type, variant_name=variant_name)

        return


    def trigger_pid_upscaling(self, allowed_to_take=None, force_upscaling=False):
        if allowed_to_take is None:
            allowed_to_take = {1: math.inf, 2: math.inf, 3: math.inf, 4: math.inf}
            
        self.log.debug('pid upscaling triggered')
        infaas_slack = self.simulator.infaas_slack

        incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
        total_peak_throughput = 0
        active_count = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_largest_batch_size()
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
                peak_throughput = batch_size * 1000 / runtime
                total_peak_throughput += peak_throughput
            if not predictor.is_failed:
                active_count += 1
        
        u_t = self.pid_scaler.compute(incoming_load, total_peak_throughput * infaas_slack)
        
        self.log.debug(f'[Time: {self.simulator.clock}] PID output u_t = {u_t}')

        # Deadband and Force upscaling bypass
        if u_t <= 0.5 and not force_upscaling:
            self.log.debug(f'[Time: {self.simulator.clock}] u_t <= 0.5, no need for PID upscaling')
            return
            
        # Give artificial boost if force_upscaling is True but u_t is low
        if force_upscaling and u_t <= 0.5:
            u_t = incoming_load

        average_predictor_throughput = total_peak_throughput / active_count if active_count > 0 else 1.0
        
        # Calculate Kp dynamically for tuning
        self.pid_scaler.Kp = 1.0 / average_predictor_throughput if average_predictor_throughput > 0 else 0.1
        self.pid_scaler.Ki = 0.1 * self.pid_scaler.Kp
        
        all_possible_actions = []
        for variant in self.simulator.model_variants[self.isi]:
            acc = self.variant_accuracies.get((self.isi, variant), 0.0)
            
            for acc_enum in [AccType.CPU, AccType.GPU, AccType.VPU, AccType.FPGA]:
                acc_type_val = acc_enum.value
                if self.simulator.available_predictors[acc_type_val-1] > 0 and allowed_to_take[acc_type_val] > 0:
                    # Find best batch size throughput for this variant/acc
                    best_tp = 0
                    for bs in self.simulator.allowed_batch_sizes:
                        if (self.isi, variant, bs) in self.variant_runtimes[acc_type_val]:
                            rt = self.variant_runtimes[acc_type_val][(self.isi, variant, bs)]
                            if rt not in [0, math.inf]:
                                tp = bs * 1000 / rt
                                if tp > best_tp:
                                    best_tp = tp
                                    
                    if best_tp > 0:
                        # gain = tp / (100.0001 - acc) (Assuming accuracy is normalized like 0.9. If it's percentage 90.0, adjust)
                        # We use 100.0001 instead of 1.0001 because accuracy represents percentage 0-100 here in INFaaS
                        gain = best_tp / (100.0001 - acc)
                        # gain = best_tp
                        all_possible_actions.append({
                            'variant': variant, 'acc_type': acc_enum,
                            'tp': best_tp, 'acc': acc, 'gain': gain
                        })

        # 2. Sắp xếp toàn cục theo Gain giảm dần (Tốt nhất lên đầu)
        all_possible_actions.sort(key=lambda x: x['gain'], reverse=True)

        # 3. For each candidate, add at most one predictor if quota and hardware allow
        for action in all_possible_actions:
            acc_type_val = action['acc_type'].value
            if allowed_to_take[acc_type_val] <= 0:
                continue
            if self.simulator.available_predictors[acc_type_val - 1] <= 0:
                continue

            largest_bs = self.get_largest_batch_size(
                model_variant=action['variant'], acc_type=acc_type_val)
            if largest_bs == 0:
                continue

            self.add_predictor(acc_type=action['acc_type'], variant_name=action['variant'])
            self.simulator.available_predictors[acc_type_val - 1] -= 1
            allowed_to_take[acc_type_val] -= 1
            self.log.debug(
                f"[Time: {self.simulator.clock}] Executed UPGRADE/REPLICATE for "
                f"{action['variant']} on HW {acc_type_val} (PID u_t={u_t})")

        return

    def trigger_pid_downscaling(self):
        self.log.debug('pid downscaling triggered')
        infaas_slack = self.simulator.infaas_slack

        incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
        total_peak_throughput = 0
        active_count = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            batch_size = predictor.get_largest_batch_size()
            if batch_size == 0:
                runtime = math.inf
            else:
                runtime = self.variant_runtimes[predictor.acc_type][(self.isi, predictor.variant_name, batch_size)]
                peak_throughput = batch_size * 1000 / runtime
                total_peak_throughput += peak_throughput
            if not predictor.is_failed:
                active_count += 1
                
        u_t = self.pid_scaler.compute(incoming_load, total_peak_throughput * infaas_slack)
        self.log.debug(f'[Time: {self.simulator.clock}] PID output u_t = {u_t}')

        # Deadband
        if u_t >= -1.5:
            self.log.debug(f'[Time: {self.simulator.clock}] u_t >= -1.5, no need for PID downscaling')
            return

        # 1. Healthy predictors sorted by ascending accuracy (remove lowest-accuracy first)
        running_predictors = [p for p in self.predictors.values() if not p.is_failed]

        def get_acc(p):
            return self.variant_accuracies.get((self.isi, p.variant_name), 0.0)

        running_predictors.sort(key=get_acc)

        # 2. Remove up to one predictor per call (try next candidate if removal fails).
        for p in running_predictors:
            remaining_active = sum(1 for prod in self.predictors.values() if not prod.is_failed)
            if incoming_load > 0 and remaining_active <= 1:
                self.log.debug(
                    f"[Time: {self.simulator.clock}] Anti-starvation prevented removal of last "
                    f"predictor {p.id} for executor {self.isi}")
                break

            curr_bs = p.get_largest_batch_size()
            if curr_bs > 0:
                runtime = self.variant_runtimes[p.acc_type][(self.isi, p.variant_name, curr_bs)]
                p_tp = curr_bs * 1000 / runtime
            else:
                p_tp = 0

            if not self.remove_predictor_by_id(p.id):
                continue

            self.simulator.available_predictors[p.acc_type - 1] += 1
            self.log.debug(
                f"[Time: {self.simulator.clock}] Removed predictor {p.id} to save {p_tp} throughput")
            break

        return

    
    def model_variant_infaas_cost(self, model_variant):
        ''' Returns the accuracy cost of a model variant
        '''
        isi = self.simulator.get_isi_from_variant_name(model_variant)
        self.log.debug(f'[Time: {self.simulator.clock}] model_variant_infaas_cost, isi: {isi}, model_variant: '
                      f'{model_variant}, self.variant_accuracies: {self.variant_accuracies}')
        model_variants = dict(filter(lambda x: x[0][0]==isi, self.variant_accuracies.items()))
        self.log.debug(f'[Time: {self.simulator.clock}] model_variants: {model_variants}')
        max_accuracy = max(model_variants.values())
        self.log.debug(f'[Time: {self.simulator.clock}] max accuracy: {max_accuracy}')
        cost = max_accuracy - model_variants[(isi, model_variant)]
        self.log.debug(f'[Time: {self.simulator.clock}] cost: {cost}')
        return cost

    def finish_request(self, event, clock):
        if event.id not in self.assigned_requests:
            self.log.warn(f'[Time: {self.simulator.clock}] ERROR: Could not find assigned request.')
            time.sleep(1)
            return False
        
        predictor = self.assigned_requests[event.id]

        finished = predictor.finish_request(event)
        if finished:
            # Track successful request for success rate calculation
            predictor.increment_successful_requests()
            del self.assigned_requests[event.id]
            self.log.debug(f'[Time: {self.simulator.clock}] Finished request for {event.desc} at predictor {predictor.id}. (Time: {clock})')
            return True
        else:
            self.log.debug(f'[Time: {self.simulator.clock}] WARN: Could not finish request at predictor {predictor.id}, '
                    f'executor {self.id}. (Time: {clock})')
            return False

    def estimate_throuhput_of_executor_per_100_ms(self):
        throughput = 0
        for key in self.predictors:
            predictor = self.predictors[key]
            throughput += predictor.peak_throughput / 1000 * self.interval_time
        return throughput
    
    def enqueue_request(self, event, clock):
        ''' When batching is enabled, we send an incoming request to the queue of an
        appropriate predictor. The predictor will dequeue the request and process it
        with a batch of requests.
        '''
        self.log.debug(f'[Time: {self.simulator.clock}] enqueuing request for isi: {event.desc}, arrived at: {self.isi}, id: {self.id}')
        if clock > self.period_interval_end_time + self.interval_time:
            self.period_interval_end_time = clock
            # self.model.update(self.num_requests_per_interval)
            self.model.num_update += 1
            
            if self.model.num_update > self.threshold:
                self.one_step_predict = self.num_requests_per_interval
            self.num_requests_per_interval = 0
        self.num_requests_per_interval += 1

        if self.task_assignment == TaskAssignment.CANARY:
                
            if len(self.canary_routing_table) == 0:
                self.simulator.bump_failed_request_stats(event)
                self.log.debug(f'[Time: {self.simulator.clock}] failed request because routing table is empty')
                return
            
            if self.simulator.model_assignment == 'ilp' and self.simulator.use_proportional == True:
                selected = None
                # Filter out failed predictors
                healthy_predictors = dict(filter(lambda x: not x[1].is_failed, self.predictors.items()))
                if len(healthy_predictors) == 0:
                    self.simulator.bump_failed_request_stats(event)
                    self.log.warn(f'[Time: {self.simulator.clock}] failed request because no healthy predictor available')
                    return
                
                weights = list(map(lambda x: x.peak_throughput, healthy_predictors.values()))
                weights = np.ones(len(healthy_predictors))
                self.log.debug(f'[Time: {self.simulator.clock}] weights: {weights}')
                if not(any(x > 0 for x in weights)):
                    self.simulator.bump_failed_request_stats(event)
                    self.log.warn(f'[Time: {self.simulator.clock}] failed request because no predictor has throughput more than 0')
                    return
                selected = random.choices(list(healthy_predictors.values()),
                                          weights=weights,
                                          k=1)[0]
                acc_type_unconverted = AccType(selected.acc_type).name
                acc_type_converted = acc_type_unconverted
                variant_name = selected.variant_name
                selected = (acc_type_converted, variant_name)

            else:
                selected = random.choices(list(self.canary_routing_table.keys()),
                                        weights=list(self.canary_routing_table.values()),
                                        k=1)[0]
                (acc_type_unconverted, variant_name) = selected
                acc_type_converted = ACC_CONVERSION[acc_type_unconverted]
                selected = (acc_type_converted, variant_name)

            variants_dict = dict(filter(lambda x: (AccType(x[1].acc_type).name, x[1].variant_name) == selected
                                        and not x[1].is_failed,
                                        self.predictors.items()))
            variants = list(variants_dict.keys())

            if len(variants) == 0:
                # Instead of forcefully adding a predictor here, we should fail this
                # request instead
                self.simulator.bump_failed_request_stats(event)
                self.log.debug(f'[Time: {self.simulator.clock}] No healthy predictor found for {selected}')
                return

            self.log.debug(f'[Time: {self.simulator.clock}] Variants: {variants}')
            selected_predictor_id = random.choice(variants)
            self.log.debug(f'[Time: {self.simulator.clock}] Selected predictor id: {selected_predictor_id}')
            selected_predictor = self.predictors[selected_predictor_id]
            self.log.debug(f'[Time: {self.simulator.clock}] Selected predictor: {selected_predictor}')

            selected_predictor.enqueue_request(event, clock)
            self.assigned_requests[event.id] = selected_predictor
            return
        
        elif self.task_assignment == TaskAssignment.INFAAS:
            
            self.log.debug(f'[Time: {self.simulator.clock}] Selecting predictor for batch request processing with INFaaS')

            accuracy_filtered_predictors = list(filter(lambda key: self.predictors[key].profiled_accuracy >= event.accuracy, self.predictors))

            predictor = None
            infaas_candidates = []
            not_found_reason = 'None'

            # There is atleast one predictor that matches the accuracy requirement of the request
            if len(accuracy_filtered_predictors) > 0:
                # If there is any predictor that can serve request
                # max_score = 0
                for key in accuracy_filtered_predictors:
                    
                    # _predictor = self.predictors[key]
                    # score = self.eval(_predictor)
                    # if score > max_score and score != 0:
                    #     max_score = score
                    #     predictor = _predictor
                    _predictor = self.predictors[key]
                    
                    if _predictor.is_failed:
                        self.log.debug(f'[Time: {self.simulator.clock}] Skipping failed predictor {_predictor.id}')
                        continue
                    
                    batch_size = _predictor.get_infaas_batch_size()
                    executor_isi = _predictor.executor.isi
                    if batch_size == 0:
                        profiled_latency = math.inf
                        peak_throughput = 0
                    else:
                        profiled_latency = _predictor.profiled_latencies[(executor_isi, _predictor.variant_name, batch_size)]
                        peak_throughput = math.floor(batch_size * 1000 / profiled_latency)
                    queued_requests = len(_predictor.request_dict)

                    self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                    self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                    if peak_throughput > queued_requests:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        infaas_candidates.append(_predictor)
                    else:
                        continue

                if len(infaas_candidates) > 0:
                    infaas_candidates.sort(key=lambda x: x.load)

                    predictor = infaas_candidates[0]
                    self.log.debug(f'[Time: {self.simulator.clock}] predictor found: {predictor}')
                else:
                    not_found_reason = 'latency_not_met'
                    self.log.debug(f'[Time: {self.simulator.clock}] predictor not found because latency SLO not met')
            else:
                # There is no predictor that even matches the accuracy requirement of the request
                not_found_reason = 'accuracy_not_met'
                self.log.debug(f'[Time: {self.simulator.clock}] predictor not found because accuracy not met')
            
            # No predictor has been found yet, either because accuracy not met or deadline not met
            if predictor is None:
                # Now we try to find an inactive model variant that can meet accuracy+deadline
                isi_name = event.desc
                inactive_candidates = {}
                checked_variants = set(map(lambda key: self.predictors[key].variant_name, self.predictors))
                self.log.debug(f'[Time: {self.simulator.clock}] checked variants: {checked_variants}')

                for model_variant in self.model_variants[isi_name]:
                    # If we already checked for this variant
                    if model_variant in checked_variants:
                        continue
                    else:
                        for acc_type in AccType:
                            predictor_type = acc_type.value
                            largest_batch_size = self.get_largest_batch_size(model_variant=model_variant, acc_type=acc_type.value)
                            
                            if largest_batch_size == 0:
                                largest_batch_size = 1

                            runtime = self.variant_runtimes[predictor_type][(isi_name, model_variant, largest_batch_size)]

                            self.log.debug(f'[Time: {self.simulator.clock}] infaas, runtime: {runtime}, deadline: {event.deadline}')
                            
                            loadtime = self.variant_loadtimes[(isi_name, model_variant)]
                            total_time = runtime + loadtime

                            if total_time < event.deadline:
                                inactive_candidates[(model_variant, acc_type)] = total_time
                self.log.debug(f'[Time: {self.simulator.clock}] inactive candidates: {inactive_candidates}')

                for candidate in inactive_candidates:
                    model_variant, acc_type = candidate

                    if self.num_predictor_types[acc_type.value-1 + event.qos_level*4] < self.max_acc_per_type and self.simulator.available_predictors[acc_type.value-1] > 0:
                        predictor_id = self.add_predictor(acc_type=acc_type, variant_name=model_variant)
                        self.simulator.available_predictors[acc_type.value-1] -= 1
                        predictor = self.predictors[predictor_id]
                        self.log.debug(f'Predictor {predictor} added from inactive variants')
                        break

            # (Line 8) If we still cannot find one, we try to serve with the closest
            # possible accuracy and/or deadline
            if predictor is None:
                self.log.debug('No predictor found from inactive variants either')
                # Filter out failed predictors before sorting
                healthy_predictors = dict(filter(lambda x: not x[1].is_failed, self.predictors.items()))
                if len(healthy_predictors) == 0:
                    self.log.warn(f'[Time: {self.simulator.clock}] No healthy predictors available')
                    # Continue to final check below
                else:
                    closest_acc_candidates = sorted(healthy_predictors, key=lambda x: abs(healthy_predictors[x].profiled_accuracy - event.accuracy))

                    for candidate in closest_acc_candidates:
                        _predictor = healthy_predictors[candidate]
                        variant_name = _predictor.variant_name
                        acc_type = _predictor.acc_type
                        batch_size = _predictor.get_infaas_batch_size()

                        if batch_size == 0:
                            batch_size = 1

                        runtime = self.variant_runtimes[acc_type][(isi_name, variant_name, batch_size)]

                        peak_throughput = math.floor(batch_size * 1000 / runtime)
                        queued_requests = len(_predictor.request_dict)

                        self.log.debug(f'[Time: {self.simulator.clock}] Throughput: {peak_throughput}')
                        self.log.debug(f'[Time: {self.simulator.clock}] Queued requests: {queued_requests}')
                        if peak_throughput > queued_requests and runtime <= event.deadline:
                            _predictor.set_load(float(queued_requests)/peak_throughput)
                            predictor = _predictor
                            self.log.debug(f'[Time: {self.simulator.clock}] closest predictor {predictor} found')
                            break
                        else:
                            continue

            if predictor is None:
                self.log.debug(f'[Time: {self.simulator.clock}] infaas: predictor not found. not sure what to do here')
                # Filter out failed predictors before choosing
                healthy_predictors = dict(filter(lambda x: not x[1].is_failed, self.predictors.items()))
                if len(healthy_predictors) == 0:
                    self.simulator.bump_failed_request_stats(event)
                    self.log.warn(f'[Time: {self.simulator.clock}] failed request because no healthy predictor available')
                    return
                closest_acc_candidates = sorted(healthy_predictors, key=lambda x: abs(healthy_predictors[x].profiled_accuracy - event.accuracy))
                if len(closest_acc_candidates) == 0:
                    self.simulator.bump_failed_request_stats(event)
                    return
                predictor = healthy_predictors[random.choice(closest_acc_candidates)]

            self.log.debug(f'[Time: {self.simulator.clock}] enqueuing request at predictor {predictor}')
            predictor.enqueue_request(event, clock)
            self.assigned_requests[event.id] = predictor
            return
        
        elif self.task_assignment == TaskAssignment.PROPOSED:
            self.log.debug(f'[Time: {self.simulator.clock}] Selecting predictor for batch request processing with INFaaS')

            accuracy_filtered_predictors = list(filter(lambda key: self.predictors[key].profiled_accuracy >= event.accuracy, self.predictors))
            predictor = None
            candidates = []
            signal = False
            
            demand = self.one_step_predict
            throughput = self.estimate_throuhput_of_executor_per_100_ms()
            efficiency = True
            # if demand is not None and throughput is not None and demand > throughput:
                # print(f'demand: {demand}, throughput: {throughput}')
                # time.sleep(0.25)
                # efficiency = False
            
            if len(accuracy_filtered_predictors) > 0:
                max_score = 0
                for key in accuracy_filtered_predictors:
                    _predictor = self.predictors[key]
                    if _predictor.is_failed:
                        continue
                   
                    score = self.eval(_predictor, efficiency)
                    
                    if score > max_score:
                        max_score = score
                        predictor = _predictor
                # if predictor is not None and predictor.busy:
                #     print(f'predictor is busy: {predictor}')
                #     time.sleep(0.25)
                # if predictor is not None and max_score < 0.3:
                #     signal = True
                # if predictor.busy:
            if predictor is None:
                isi_name = event.desc
                inactive_candidates = {}
                checked_variants = set(map(lambda key: self.predictors[key].variant_name, self.predictors))
                
                for model_variant in self.model_variants[isi_name]:
                    # if model_variant in checked_variants:
                    #     continue
                    if self.variant_accuracies[(isi_name, model_variant)] < event.accuracy:
                        continue
                    else:
                        for acc_type in AccType:
                            predictor_type = acc_type.value
                            largest_batch_size = self.get_largest_batch_size(model_variant=model_variant, acc_type=acc_type.value)
                            if largest_batch_size == 0:
                                largest_batch_size = 1
                            runtime = self.variant_runtimes[predictor_type][(isi_name, model_variant, largest_batch_size)]
                            if math.isinf(runtime):
                                continue
                            loadtime = self.variant_loadtimes[(isi_name, model_variant)]
                            total_time = runtime + loadtime
                            if total_time < event.deadline:
                                inactive_candidates[(model_variant, acc_type)] = total_time

                for candidate in inactive_candidates:
                    model_variant, acc_type = candidate
                    
                    # 1. Tinh tong luong request toan he thong
                    total_incoming_load = sum(self.simulator.total_requests_arr)
                    # 2. Tinh ti le request cua model nay
                    incoming_load = self.simulator.total_requests_arr[self.simulator.isi_to_idx[self.isi]]
                    load_ratio = incoming_load / total_incoming_load if total_incoming_load > 0 else 0
                    
                    # 3. Tinh nang luc cap phat hien co cho acc_type tong the
                    acc_type_idx = acc_type.value - 1
                    available_hardware = self.simulator.available_predictors[acc_type_idx]
                    
                    # Estimate the total global capacity for this hardware
                    # (Available in resource pool + total already consumed across all executors)
                    consumed_across_all = sum(
                        e.num_predictor_types[acc_type_idx + event.qos_level * 4] 
                        for e in self.simulator.executors.values()
                    )
                    total_hw_capacity = available_hardware + consumed_across_all
                    
                    # 4. Tinh quota ma model nay duoc thep chiem dung
                    quota = max(1, math.ceil(total_hw_capacity * load_ratio))
                    current_active = self.num_predictor_types[acc_type_idx + event.qos_level * 4]
                    
                    if current_active < quota and self.simulator.available_predictors[acc_type_idx] > 0:
                        predictor_id = self.add_predictor(acc_type=acc_type, variant_name=model_variant)
                        self.simulator.available_predictors[acc_type_idx] -= 1
                        predictor = self.predictors[predictor_id]
                        break
                    else:
                        self.log.debug(f"[Time: {self.simulator.clock}] Model {self.isi} denied predictor allocation (Active: {current_active}, Quota: {quota})")

            if predictor is None:
                healthy_predictors = dict(filter(lambda x: not x[1].is_failed, self.predictors.items()))
                if len(healthy_predictors) == 0:
                    self.simulator.bump_failed_request_stats(event)
                    self.log.warn(f'[Time: {self.simulator.clock}] No healthy predictors available for PROPOSED fallback')
                    return
                
                closest_acc_candidates = sorted(healthy_predictors, key=lambda x: abs(healthy_predictors[x].profiled_accuracy - event.accuracy))
                for candidate in closest_acc_candidates:
                    _predictor = healthy_predictors[candidate]
                    variant_name = _predictor.variant_name
                    acc_type = _predictor.acc_type
                    batch_size = _predictor.max_batch_size

                    if batch_size == 0:
                        batch_size = 1

                    runtime = self.variant_runtimes[acc_type][(isi_name, variant_name, batch_size)]

                    peak_throughput = math.floor(batch_size * 1000 / runtime)
                    queued_requests = len(_predictor.request_dict)

                    if peak_throughput > queued_requests and runtime <= event.deadline:
                        _predictor.set_load(float(queued_requests)/peak_throughput)
                        predictor = _predictor
                        break
                    else:
                        continue
                    
            if predictor is None:
                self.simulator.bump_failed_request_stats(event)
                return
            predictor.enqueue_request(event, clock, signal)
            self.assigned_requests[event.id] = predictor
            return

    def eval(self, predictor, efficiency):
        current_size = len(predictor.request_queue)
        t_base = self.variant_runtimes[predictor.acc_type][(predictor.executor.isi, predictor.variant_name, 1)]
        
        if current_size > predictor.max_batch_size or predictor.max_batch_size == 0:
            return 0
        if current_size == 0 and not predictor.busy:
            return 1
        if predictor.busy:
            # Get the processing time for max batch size
            max_batch_size_time = self.variant_runtimes[predictor.acc_type][(predictor.executor.isi, predictor.variant_name, predictor.max_batch_size)]
            return t_base / max_batch_size_time
        first_request = predictor.request_queue[0]
        avg_waiting_time = (self.simulator.clock - first_request.start_time) / current_size
        size_norm = predictor.find_batch_size_with_len(current_size+1)
        if size_norm == 0:
            return 0
        ratio = self.variant_ratios[predictor.acc_type][(predictor.executor.isi, predictor.variant_name, size_norm)]
        if ratio is None:
            return 0
        if efficiency:
            return (current_size + 1) * t_base / (avg_waiting_time * current_size + ratio * t_base)
        else:
            return avg_waiting_time / (t_base*ratio)
        return score
    
    def apply_routing_table(self, routing_table={}):
        ''' Applies a given routing table to change the executor's current
        canary routing table
        '''
        self.log.debug(f'[Time: {self.simulator.clock}] Executor: {self.isi}, Previous routing table: {self.canary_routing_table},'
                      f' new routing table: {routing_table}')

        self.canary_routing_table = routing_table
        return

    
    def get_largest_batch_size(self, model_variant, acc_type):
        largest_batch_sizes = self.simulator.get_largest_batch_sizes()

        if acc_type == 1:
            acc_type = 'CPU'
        elif acc_type == 2:
            acc_type = 'GPU_AMPERE'
        elif acc_type == 3:
            acc_type = 'VPU'
        elif acc_type == 4:
            acc_type = 'GPU_PASCAL'
        
        largest_batch_size = largest_batch_sizes[(acc_type, model_variant)]
        return largest_batch_size

    
    def predictors_by_variant_name(self):
        ''' Returns the list of predictors currently hosted by the executor,
        listing the variant name for each predictor
        '''
        predictor_dict = list(map(lambda x: x[1].variant_name, self.predictors.items()))
        return predictor_dict
                    