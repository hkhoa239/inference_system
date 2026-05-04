import logging
import time
import uuid
import numpy as np
from enum import Enum
from core.common import TaskAssignment
from core.exceptions import PredictorException
import inspect



class AccType(Enum):
    CPU = 1
    GPU = 2
    VPU = 3
    FPGA = 4

    def __lt__(self, other):
        if self.__class__ is other.__class__:
           return self.value < other.value
        else:
            return NotImplemented


class Predictor:
    def __init__(self, logging_level, acc_type=AccType.CPU, qos_level=0,
                 profiled_accuracy=100.0, profiled_latencies={}, variant_name=None,
                 executor=None, simulator=None, configured_max_batch_size=None,
                 predictor_id=None, variant_ratios={}):
        # attributes related to predictor hardware
        self.log = logging.getLogger(__name__)
        self.log.setLevel(logging_level)
        self.logging_level = logging_level

        self.id = predictor_id if predictor_id is not None else uuid.uuid4().hex
        self.acc_type = acc_type
        self.variant_name = variant_name
        self.qos_level = qos_level
        self.profiled_accuracy = profiled_accuracy
        self.profiled_latencies = profiled_latencies
        self.variant_ratios = variant_ratios

        # attributes related to current status
        self.busy = False
        self.busy_till = None
        self.request_dict = {}

        # Batching-related variables (by default we have a batch size of 1)
        self.request_queue = []
        self.event_counter = 0
        self.slo_expiring_dict = {}
        self.expiring_waiting = False

        self.load = None

        self.executor = executor
        self.simulator = simulator

        self.batch_sizes_allowed = self.simulator.allowed_batch_sizes
        self.configured_max_batch_size = configured_max_batch_size
        self.max_batch_size = self.get_largest_batch_size()

        self.served_requests_per_step = 0
        self.incoming_requests_per_step = 0
        if self.max_batch_size == 0:
            self.peak_throughput = 0
        else:
            self.peak_throughput = self.max_batch_size * 1000 / profiled_latencies[(self.executor.isi,
                                                                                    variant_name,
                                                                                    self.max_batch_size)]
        
        # Success rate tracking for PROPOSED algorithm
        self.total_requests_processed = 0
        self.total_successful_requests = 0
        self.total_failed_requests = 0
        self.success_rate = 1.0  # Start with 1.0 (optimistic) 

        self.batching_algo = self.simulator.batching_algo

        # Only needed if model assignment and job scheduling policies are INFaaS v2
        self.infaas_batch_size = self.max_batch_size
        self.infaas_cost = np.inf
        self.set_infaas_cost()
        self.aimd_batch_size = 1

        self.batch_expiring_set = False

        self.task_assignment = self.executor.task_assignment
        
        # Failure-related attributes
        self.is_failed = False
        self.failure_time = None
        self.recovery_time = None
        self.scheduled_failure_time = None  # Next scheduled failure time
        
        # If the maximum batch size is 0, that means that predictor cannot even
        # serve a batch size of 1 without violating latency SLO
        if self.max_batch_size == 0:
            self.busy = True
        
        predictor_log = logging.FileHandler(f'logs/per_predictor/{self.id}.txt')
        predictor_log.setLevel(logging.INFO)
        self.predictor_log = logging.getLogger(self.id)
        self.predictor_log.addHandler(predictor_log)
        self.predictor_log.debug(f'{self.variant_name},{self.acc_type},{self.max_batch_size},'
                                f'{self.executor.isi}')
        self.predictor_log.debug(self.profiled_latencies)

        return

    
    def set_load(self, load):
        self.load = load
        return
    
    def increment_total_requests(self):
        """Increment total requests when a request is enqueued"""
        self.total_requests_processed += 1
        # self.update_success_rate()
        return
    
    def increment_successful_requests(self):
        """Increment successful requests when a request completes successfully"""
        self.total_successful_requests += 1
        # self.update_success_rate()
        return
    
    def increment_failed_requests(self):
        """Track when a request fails (no need to increment total, as it was already counted at enqueue)"""
        # Note: We don't increment total_requests_processed here because it was already 
        # incremented when the request was enqueued
        # self.update_success_rate()
        self.total_failed_requests += 1
        return
    
    def update_success_rate(self):
        """Update the success rate based on total successful and total processed"""
        if self.total_requests_processed > 0:
            self.success_rate = (self.total_requests_processed - self.total_failed_requests) / self.total_requests_processed
        else:
            self.success_rate = 1.0  # Start with optimistic 1.0
        return
    
    def get_success_rate(self):
        """Get the current success rate"""
        self.update_success_rate()
        return self.success_rate

    
    def increase_aimd_batch_size(self):
        ''' Since we only allow multiple of 4 batch sizes after 8, AIMD can only
         go one step up to the next available batch size
        '''
        self.simulator.aimd_stats['increased'] += 1
        self.log.debug(f'[Time: {self.simulator.clock}] increase_aimd_batch_size: current batch size: {self.aimd_batch_size}')
        current_idx = self.batch_sizes_allowed.index(self.aimd_batch_size)
        if current_idx < len(self.batch_sizes_allowed) - 1:
            new_idx = current_idx + 1
            self.aimd_batch_size = self.batch_sizes_allowed[new_idx]
            current_idx = new_idx
        self.log.debug(f'[Time: {self.simulator.clock}] increase_aimd_batch_size: batch size set: {self.aimd_batch_size}')
        return

    
    def decrease_aimd_batch_size(self):
        ''' Since we only allow multiple of 4 batch sizes after 8, AIMD can only
         go one step down to the previous available batch size
        '''
        self.simulator.aimd_stats['decreased'] += 1
        self.log.debug(f'[Time: {self.simulator.clock}] decrease_aimd_batch_size: current batch size: {self.aimd_batch_size}')
        current_idx = self.batch_sizes_allowed.index(self.aimd_batch_size)
        if current_idx > 0:
            new_idx = current_idx - 1
            self.aimd_batch_size = self.batch_sizes_allowed[new_idx]
            current_idx = new_idx
        self.log.debug(f'[Time: {self.simulator.clock}] decrease_aimd_batch_size: batch size set: {self.aimd_batch_size}')
        return

    
    def get_infaas_cost(self):
        return self.infaas_cost

    
    def set_infaas_cost(self):
        ''' The cost of this model variant is the drop in accuracy when compared
        to the most accurate model in the model family
        '''
        all_variant_accuracies = self.executor.variant_accuracies
        model_name = self.executor.isi
        model_variant_accuracies = dict(filter(lambda x: x[0][0]==model_name,
                                               all_variant_accuracies.items()))

        highest_accuracy = max(model_variant_accuracies.values())
        accuracy_drop = highest_accuracy - self.profiled_accuracy
        self.infaas_cost = accuracy_drop
        return

    
    def get_infaas_batch_size(self):
        return self.infaas_batch_size

    
    def set_infaas_batch_size(self, batch_size):
        self.infaas_batch_size = batch_size
        return

    
    def get_largest_batch_size(self):
        largest_batch_sizes = self.simulator.get_largest_batch_sizes()

        acc_type = self.acc_type
        if acc_type == 1:
            acc_type = 'CPU'
        elif acc_type == 2:
            acc_type = 'GPU_AMPERE'
        elif acc_type == 3:
            acc_type = 'VPU'
        elif acc_type == 4:
            acc_type = 'GPU_PASCAL'
        
        largest_batch_size = largest_batch_sizes[(acc_type, self.variant_name)]
        
        # If self.configured_max_batch_size is None, there is no maximum batch size
        # specified, so we can use the largest batch size for the given accelerator
        # Otherwise, we need to cap it by self.configured_max_batch_size which is a
        # configuration parameter
        if self.configured_max_batch_size is not None:
            largest_batch_size = min(largest_batch_size, self.configured_max_batch_size)
        return largest_batch_size
    

    def assign_request(self, event, clock):
        # If request can be finished within deadline, return end_time,
        # else return None (failed request)
        
        if self.busy:
            end_time = self.busy_till + event.runtime
        else:
            end_time = clock + event.runtime
        if end_time <= event.start_time + event.deadline:
            self.busy = True
            self.busy_till = end_time
            self.request_dict[event.id] = 1
            return end_time
        else:
            return None

    
    def finish_request(self, event):
        if event.id not in self.request_dict:
            return False
        
        self.served_requests_per_step += 1
        del self.request_dict[event.id]
        if len(self.request_dict) == 0:
            self.busy_till = None

        return True

    def find_batch_size_with_len(self, le):
        for i in self.batch_sizes_allowed:
            if le <= i:
                return i
        return self.max_batch_size

    def enqueue_request_kalman(self, event, clock, signal=False):
        
        self.predictor_log.debug(f'enqueued,{clock}')
        self.request_dict[event.id] = 1
        self.request_queue.append(event)
        self.event_counter += 1
        self.incoming_requests_per_step += 1
        
        # Track total requests for success rate calculation
        self.increment_total_requests()
        
        if self.busy:
            self.generate_head_slo_expiring()
            return
    

        # Adaptive batching using Kalman filter prediction
        # If we have a prediction and multiple requests in queue, decide whether to batch now or wait
        if self.executor.one_step_predict is not None and len(self.request_queue) > 1:
            # Cache frequently accessed values to reduce redundant lookups
            head_request = self.request_queue[0]
            queue_length = len(self.request_queue)
            current_batch_size = self.find_batch_size(queue_length)
            time_since_head_arrival = clock - head_request.start_time
            
            # Calculate predicted load and adapt batch size accordingly
            predicted_request_count = self.executor.one_step_predict
            executor_throughput = self.executor.estimate_throuhput_of_executor_per_100_ms()
            
            # Calculate adaptive batch size based on predicted load vs actual capacity
            # This scales the peak throughput by the ratio of predicted to estimated requests
            adaptive_load_factor = predicted_request_count / executor_throughput
            adaptive_batch_size_estimate = adaptive_load_factor * self.max_batch_size
            
            adaptive_batch_size = self.find_batch_size_with_len(adaptive_batch_size_estimate)
            
            # Calculate average waiting time per request currently in queue
            avg_waiting_time_per_request = time_since_head_arrival / (queue_length - 1)
            
            # Estimate average processing time if we wait for adaptive batch size
            # Formula: (waiting_time * (batch_size - 1) + processing_latency) / batch_size
            adaptive_batch_latency = self.batch_processing_latency(adaptive_batch_size, head_request)
            predicted_avg_processing_time = (avg_waiting_time_per_request * (adaptive_batch_size - 1) + 
                                            adaptive_batch_latency) / adaptive_batch_size
            
            # Calculate current average processing time if we batch immediately
            current_batch_latency = self.batch_processing_latency(current_batch_size, head_request)
            current_avg_processing_time = (current_batch_latency + time_since_head_arrival) / queue_length
            
            # If waiting would increase average processing time, process immediately
            if predicted_avg_processing_time > current_avg_processing_time:
                self.process_batch(clock, current_batch_size)
                return
            
        
        # Pop while first expires
        first_request_expiring = True
        queued_requests = len(self.request_queue)
        while first_request_expiring and queued_requests > 0:
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline
            
            batch_size = self.find_batch_size(queued_requests)
            if batch_size == -1:
                batch_size = self.max_batch_size
            batch_processing_time = self.batch_processing_latency(batch_size, first_request)
            popped = False
            if clock + batch_processing_time > first_request_expiration:
                failed_request = self.request_queue.pop(0)
                self.simulator.bump_failed_request_stats(failed_request)
                self.increment_failed_requests()  # Track failure for success rate
                queued_requests = len(self.request_queue)
                popped = True
            else:
                first_request_expiring = False        
        self.generate_head_slo_expiring()
        
        if queued_requests == 0:
            return
        
        batch_size = self.find_batch_size(queued_requests)
        if batch_size == -1:
            self.process_batch(clock, self.max_batch_size)
        else:
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline
            if clock > first_request_expiration:
                raise PredictorException('Expired request has not been removed from the queue')
            if self.batch_processing_latency(1, first_request) > first_request.deadline:
                if 'infaas' in self.simulator.model_assignment:
                    self.simulator.bump_failed_request_stats(first_request)
                    self.increment_failed_requests()  # Track failure for success rate
                else:
                    raise PredictorException(f'Request cannot be processed even with batch size '
                                            f'of 1. deadline: {first_request.deadline}, processing '
                                            f'latency: {self.batch_processing_latency(1, first_request)}')
            max_waiting_time = first_request_expiration - self.batch_processing_latency(batch_size, first_request)
            if clock < max_waiting_time:
                self.generate_slo_expiring(first_request, max_waiting_time)
                self.log.debug("Generated SLO_EXPIRING event for request to expire at max_waiting_time"
                               f"{max_waiting_time}")
            else:
               batch_size = self.find_batch_size(requests=len(self.request_queue)-1)
               self.log.debug(f'Calling process batch from enqueue_request_kalman')
               self.process_batch(clock, batch_size)
        return


    def enqueue_request_proposed(self, event, clock, signal=False):
        
        self.predictor_log.debug(f'enqueued,{clock}')
        self.request_dict[event.id] = 1
        self.request_queue.append(event)
        self.event_counter += 1
        self.incoming_requests_per_step += 1
        
        # Track total requests for success rate calculation
        self.increment_total_requests()
        
        if self.busy:
            self.generate_head_slo_expiring()
            return
        # if signal:
        #     batch_size = self.find_batch_size(len(self.request_queue))
        #     if batch_size == -1:
        #         batch_size = self.max_batch_size
        #     self.process_batch(clock, batch_size)
        #     return
        
        # else:
        if self.executor.one_step_predict is not None and len(self.request_queue) > 1:
            head_request = self.request_queue[0]
            queue_length = len(self.request_queue)
            current_batch_size = self.find_batch_size(queue_length)
            time_since_head_arrival = clock - head_request.start_time
            
            predicted_request_count = self.executor.one_step_predict
            executor_throughput = self.executor.estimate_throuhput_of_executor_per_100_ms()
            
            adaptive_load_factor = predicted_request_count / executor_throughput
            adaptive_batch_size_estimate = adaptive_load_factor * self.max_batch_size
            adaptive_batch_size = self.find_batch_size_with_len(adaptive_batch_size_estimate)
            # print(f'adaptive_batch_size_estimate: {adaptive_batch_size_estimate}')
            # time.sleep(0.5)
            avg_waiting_time_per_request = time_since_head_arrival / (queue_length - 1)
            
            adaptive_batch_latency = self.batch_processing_latency(adaptive_batch_size, head_request)
            predicted_avg_processing_time = (avg_waiting_time_per_request * (adaptive_batch_size - 1) + 
                                            adaptive_batch_latency) / adaptive_batch_size
            
            current_batch_latency = self.batch_processing_latency(current_batch_size, head_request)
            current_avg_processing_time = (current_batch_latency + time_since_head_arrival) / queue_length
        
            
            if predicted_avg_processing_time > current_avg_processing_time:
                self.process_batch(clock, current_batch_size)
                return
            
            
        first_request_expiring = True
        queued_requests = len(self.request_queue)
        while first_request_expiring and queued_requests > 0:
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline
            
            batch_size = self.find_batch_size(queued_requests)
            if batch_size == -1:
                batch_size = self.max_batch_size
            batch_processing_time = self.batch_processing_latency(batch_size, first_request)
            popped = False
            if clock + batch_processing_time > first_request_expiration:
                failed_request = self.request_queue.pop(0)
                self.simulator.bump_failed_request_stats(failed_request)
                self.increment_failed_requests()  
                queued_requests = len(self.request_queue)
                popped = True
            else:
                first_request_expiring = False        
        self.generate_head_slo_expiring()
        
        if queued_requests == 0:
            return
        
        batch_size = self.find_batch_size(queued_requests)
        if batch_size == -1:
            self.process_batch(clock, self.max_batch_size)
        else:
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline
            if clock > first_request_expiration:
                raise PredictorException('Expired request has not been removed from the queue')
            if self.batch_processing_latency(1, first_request) > first_request.deadline:
                if 'infaas' in self.simulator.model_assignment:
                    self.simulator.bump_failed_request_stats(first_request)
                    self.increment_failed_requests()  
                else:
                    raise PredictorException(f'Request cannot be processed even with batch size '
                                            f'of 1. deadline: {first_request.deadline}, processing '
                                            f'latency: {self.batch_processing_latency(1, first_request)}')
            max_waiting_time = first_request_expiration - self.batch_processing_latency(batch_size, first_request)
            if clock < max_waiting_time:
                self.generate_slo_expiring(first_request, max_waiting_time)
                self.log.debug("Generated SLO_EXPIRING event for request to expire at max_waiting_time"
                               f"{max_waiting_time}")
            else:
               batch_size = self.find_batch_size(requests=len(self.request_queue)-1)
               self.log.debug(f'Calling process batch from enqueue_request_kalman')
               self.process_batch(clock, batch_size)
        return

    
    def enqueue_request(self, event, clock, signal=False):
        ''' Add the request to the request queue of this predictor
        
        Args:
            event: The request event to enqueue
            clock: Current simulation time
            signal: If True, process all queued requests immediately after enqueueing (for PROPOSED algorithm)
        '''
        if self.is_failed:
            self.simulator.bump_failed_request_stats(event)
            self.increment_failed_requests()  # Track failure for success rate
            return
        
        if self.task_assignment == TaskAssignment.INFAAS and self.batching_algo == 'kalman':
            self.enqueue_request_kalman(event, clock)
            return
        elif self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'kalman':
            self.enqueue_request_kalman(event, clock)
            return
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'kalman':
            self.enqueue_request_proposed(event, clock, signal)
            return
        
        
        self.predictor_log.debug(f'enqueued,{clock}')
        self.request_dict[event.id] = 1
        self.request_queue.append(event)
        self.event_counter += 1
        self.incoming_requests_per_step += 1
        
        # Track total requests for success rate calculation
        self.increment_total_requests()
        
        # PROPOSED algorithm: If signal is True, process batch immediately
        
        

        # If predictor is busy, we have to wait until we get a FINISH_BATCH event
        # before we further process this request
        if self.busy:
            if self.batching_algo in ['aimd', 'nexus', 'infaas']:
                if self.batch_expiring_set == False:
                    if self.max_batch_size == 0:
                        self.simulator.bump_failed_request_stats(event)
                        self.increment_failed_requests()  # Track failure for success rate
                        return
                    if self.batching_algo == 'nexus':
                        batch_expiring_set = clock + event.deadline - self.batch_processing_latency(self.max_batch_size, event)
                    elif self.batching_algo == 'aimd':
                        batch_expiring_set = clock + event.deadline - self.batch_processing_latency(self.aimd_batch_size, event)
                    elif self.batching_algo == 'infaas':
                        batch_expiring_set = clock + event.deadline - self.batch_processing_latency(self.infaas_batch_size, event)
                    self.generate_batch_expiring(event, batch_expiring_set)
                    return
            else:
                self.generate_head_slo_expiring()
            return
        
        if signal:
            batch_size = self.find_batch_size(len(self.request_queue))
            if batch_size == -1:
                batch_size = self.max_batch_size
            self.process_batch(clock, batch_size)
            return

        # If we are past t_w(q), execute queue with q-1 requests
        # If q-1 is 0 at this point, the request deadlines are not set properly
        # and request cannot possibly be executed within deadline

        if self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'accscale':
            self.pop_while_first_expires(clock)
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            
            self.log.debug(f'[Time: {self.simulator.clock}] enqueue_request: Trying to find appropriate batch size. Number '
                           f'of requests in queue: {len(self.request_queue)}, batch size '
                           f'returned: {batch_size}')
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'accscale':
            self.pop_while_first_expires(clock)
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            self.log.debug(f'[Time: {self.simulator.clock}] enqueue_request: Trying to find appropriate batch size. Number '
                           f'of requests in queue: {len(self.request_queue)}, batch size '
                           f'returned: {batch_size}')
        elif self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'aimd':
            batch_size = self.aimd_batch_size
            if len(self.request_queue) >= self.aimd_batch_size:
                self.log.debug(f'[Time: {self.simulator.clock}] aimd calling process_batch from enqueue_request')
                self.process_batch(clock, self.aimd_batch_size)
            return
        elif self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'nexus':
            if len(self.request_queue) >= self.max_batch_size:
                self.process_batch(clock, self.max_batch_size)
            return
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'aimd':
            batch_size = self.aimd_batch_size
            if len(self.request_queue) >= batch_size:
                self.process_batch(clock, batch_size)
            return
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'infaas':
            batch_size = self.infaas_batch_size
            if len(self.request_queue) >= batch_size:
                self.process_batch(clock, batch_size)
            return
        elif self.task_assignment == TaskAssignment.INFAAS:
            batch_size = self.infaas_batch_size
            if len(self.request_queue) >= batch_size:
                self.process_batch(clock, batch_size)
            return
        else:
            raise PredictorException(f'Unexpected combination, task assignment: {self.task_assignment}, '
                                     f'batching algorithm: {self.batching_algo}')

        if batch_size == -1:
            # requests in queue exceed maximum batch size
            self.process_batch(clock, self.max_batch_size)
        elif len(self.request_queue)>0:
            
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline

            if clock > first_request_expiration:
                raise PredictorException('Expired request has not been removed from the queue')

            if self.batch_processing_latency(1, first_request) > first_request.deadline:
                if 'infaas' in self.simulator.model_assignment:
                    self.simulator.bump_failed_request_stats(first_request)
                    self.increment_failed_requests()  # Track failure for success rate
               
                else:
                    raise PredictorException(f'Request cannot be processed even with batch size '
                                            f'of 1. deadline: {first_request.deadline}, processing '
                                            f'latency: {self.batch_processing_latency(1, first_request)}')

            max_waiting_time = first_request_expiration - self.batch_processing_latency(batch_size, first_request)

            if clock < max_waiting_time:
                # we can still wait with new request in queue
                self.generate_slo_expiring(first_request, max_waiting_time)
                self.log.debug(f'[Time: {self.simulator.clock}] Generated SLO_EXPIRING event for request {event.desc} '
                               f'to expire at {max_waiting_time}')
            else:
                # if we execute a batch with the latest request, we will miss SLO
                # of first request in the queue. therefore, execute batch size q-1 requests
                if self.batching_algo == 'accscale':
                    batch_size = self.find_batch_size(requests=len(self.request_queue)-1)
                elif self.task_assignment == TaskAssignment.INFAAS:
                    batch_size = self.infaas_batch_size
                else:
                    raise PredictorException(f'Unexpected combination, task assignment: '
                                             f'{self.task_assignment}, batching algorithm: '
                                             f'{self.batching_algo}')
                self.log.debug(f'[Time: {self.simulator.clock}] Calling process batch from enqueue_request')
                self.process_batch(clock, batch_size)
                return

        return

    
    def process_batch(self, clock, batch_size):
        ''' Dequeue the first `batch_size` requests from the queue and process
        them in a batch.
        '''
        if self.busy:
            raise PredictorException('process_batch called when predictor is busy')
        
        model_asn = self.simulator.model_assignment
        if 'ilp' in model_asn or 'infaas' in model_asn or 'clipper' in model_asn:
            self.drop_expired_requests(clock)
        
        self.simulator.batch_size_counters[batch_size] += 1

        self.log.debug(f'[Time: {self.simulator.clock}] process_batch called with batch size of {batch_size}')

        self.log.debug(f'[Time: {self.simulator.clock}] Requests in queue before popping: {len(self.request_queue)}')

        if batch_size == -1:
            self.log.error(f'[Time: {self.simulator.clock}] process_batch received batch size of -1')
            time.sleep(10)


        if batch_size > self.max_batch_size:
            batch_size = self.max_batch_size

        temp_queue = []
        dequeued_requests = 0

        while dequeued_requests < batch_size and len(self.request_queue) > 0:
            temp_queue.append(self.request_queue.pop(0))
            dequeued_requests += 1

        if dequeued_requests == 0:
            return

        # Since requests have been popped from the queue, we need to generate an
        # SLO_EXPIRING event for the new request at the head of the queue
        if len(self.request_queue) > 0:
            self.generate_head_slo_expiring()

        self.log.debug(f'[Time: {self.simulator.clock}] Batch size given: {batch_size}, requests in queue after popping: '
                       f'{len(self.request_queue)}, dequeued_requests: {dequeued_requests}')

        batch_processing_time = self.batch_processing_latency(batch_size, temp_queue[0])
        finish_time = clock + batch_processing_time
        accuracy_seen = self.profiled_accuracy

        # Check if predictor will fail before batch finishes
        if self.scheduled_failure_time and finish_time > self.scheduled_failure_time:
            self.log.warn(f'[Time: {self.simulator.clock}] Predictor {self.id} will fail at {self.scheduled_failure_time} '
                         f'before batch finishes at {finish_time}. Not processing batch - '
                         f'putting requests back in queue.')
            # Put requests back at the front of the queue
            self.request_queue = temp_queue + self.request_queue
            return

        qos_met = True

        batch_finished_late = False
        aimd_negative_feedback = False
        for request in temp_queue:
            if finish_time > request.start_time + request.deadline:
                if self.task_assignment == TaskAssignment.CANARY:
                    if self.batching_algo == 'accscale':
                        batch_finished_late = True
                        pass
                    # AIMD performs lazy-dropping
                    elif self.batching_algo == 'aimd':
                        aimd_negative_feedback = True
                        batch_finished_late = True
                        pass
                    # Since Nexus already performed early-drop, no need to drop here
                    elif self.batching_algo == 'nexus':
                        batch_finished_late = True
                        pass
                    else:
                        raise PredictorException(f'unexpected batching algorithm: {self.batching_algo}')
                elif self.task_assignment == TaskAssignment.INFAAS:
                    batch_finished_late = True
                    pass
                elif self.task_assignment == TaskAssignment.PROPOSED:
                    batch_finished_late = True
                    pass
            self.simulator.generate_end_request_event(request, finish_time,
                                                    accuracy_seen, qos_met)
            
        self.simulator.generate_finish_batch_event(finish_time=finish_time,
                                                   predictor=self,
                                                   executor=self.executor)
        
        if aimd_negative_feedback:
            self.decrease_aimd_batch_size()
        else:
            self.increase_aimd_batch_size()

        self.busy = True
        self.busy_till = finish_time

        self.predictor_log.debug(f'process_batch,{clock},{batch_size},{batch_finished_late}')

        return

    
    def finish_batch_callback(self, clock):
        ''' Callback to handle a FINISH_BATCH event
        '''
        self.predictor_log.debug(f'finish_batch_callback,{clock}')

        self.busy = False
        self.busy_till = None

        if len(self.request_queue) == 0:
            return

        if self.task_assignment == TaskAssignment.CANARY:
            if self.batching_algo == 'accscale':
                if self.expiring_waiting:
                    self.expiring_waiting = False
                    batch_size = self.find_batch_size(len(self.request_queue))
                    if batch_size == -1:
                        batch_size = self.max_batch_size
                    self.process_batch(clock, batch_size)
                else:
                    if len(self.request_queue) > self.max_batch_size:
                        self.process_batch(clock, self.max_batch_size)
                return
            elif self.batching_algo == 'aimd':
                if len(self.request_queue) >= self.aimd_batch_size:
                    self.log.debug(f'[Time: {self.simulator.clock}] Calling process_batch from finish_batch_callback')
                    self.process_batch(clock, self.aimd_batch_size)
                    return
                elif len(self.request_queue) > 0 and len(self.request_queue) < self.aimd_batch_size:
                    first_request = self.request_queue[0]
                    first_request_deadline = first_request.deadline
                    batch_expiring_time = clock + first_request_deadline - self.batch_processing_latency(self.aimd_batch_size, first_request)
                    self.generate_batch_expiring(first_request, batch_expiring_time)
                    return
            elif self.batching_algo == 'nexus':
                self.batch_expiring_set = False
                if len(self.request_queue) >= self.max_batch_size:
                    self.process_batch(clock, self.max_batch_size)
                elif len(self.request_queue) > 0 and len(self.request_queue) < self.max_batch_size:
                    first_request = self.request_queue[0]
                    first_request_deadline = first_request.deadline
                    batch_expiring_time = clock + first_request_deadline - self.batch_processing_latency(self.max_batch_size, first_request)
                    batch_expiring_time = clock + first_request_deadline - self.batch_processing_latency(self.max_batch_size, first_request)
                    self.generate_batch_expiring(first_request, batch_expiring_time)
                return
            else:
                self.log.error(f'[Time: {self.simulator.clock}] finish_batch_callback: Unexpected batching algo: {self.batching_algo}')
        elif self.task_assignment == TaskAssignment.INFAAS:
            self.log.debug(f'[Time: {self.simulator.clock}] infaas batch size: {self.infaas_batch_size}')
            if len(self.request_queue) >= self.infaas_batch_size:
                self.log.debug(f'[Time: {self.simulator.clock}] Calling process_batch from finish_batch_callback for INFaaS')
                self.process_batch(clock, self.infaas_batch_size)
        elif self.task_assignment == TaskAssignment.PROPOSED:
            if self.batching_algo == 'aimd':
                if len(self.request_queue) >= self.aimd_batch_size:
                    self.log.debug(f'[Time: {self.simulator.clock}] Calling process_batch from finish_batch_callback for PROPOSED AIMD')
                    self.process_batch(clock, self.aimd_batch_size)
                return
            elif self.batching_algo == 'infaas':
                if len(self.request_queue) >= self.infaas_batch_size:
                    self.log.debug(f'[Time: {self.simulator.clock}] Calling process_batch from finish_batch_callback for PROPOSED INFaaS')
                    self.process_batch(clock, self.infaas_batch_size)
                return
            elif self.batching_algo == 'accscale':
                if self.expiring_waiting:
                    self.expiring_waiting = False
                    batch_size = self.find_batch_size(len(self.request_queue))
                    if batch_size == -1:
                        batch_size = self.max_batch_size
                    self.process_batch(clock, batch_size)
                else:
                    if len(self.request_queue) > self.max_batch_size:
                        self.process_batch(clock, self.max_batch_size)
                return
            elif self.batching_algo == 'kalman':
                if self.expiring_waiting:
                    self.expiring_waiting = False
                    batch_size = self.find_batch_size(len(self.request_queue))
                    if batch_size == -1:
                        batch_size = self.max_batch_size
                    self.process_batch(clock, batch_size)
                else:
                    if len(self.request_queue) > self.max_batch_size:
                        self.process_batch(clock, self.max_batch_size)
                return
        else:
            self.log.error(f'[Time: {self.simulator.clock}] finish_batch_callback encountered unexpected task '
                          f'assignment algorithm: {self.task_assignment}')

        return

    
    def pop_while_first_expires(self, clock):
        ''' This function removes the first request in the queue if it would expire
        by executing all the requests in the queue in a batch or with the maximum
        batch size allowed, iteratively until we do not have any request in the queue
        that would expire
        '''
        if self.batching_algo in ['aimd']:
            raise PredictorException(f'{self.batching_algo} should not be using '
                                     f'pop_while_first_expires() since it drops request using '
                                     f'an assumption of SLO_EXPIRING events which are not '
                                     f'used for this batching algorithm')
        
        # Assume first request is expiring
        first_request_expiring = True
        queued_requests = len(self.request_queue)

        while first_request_expiring and queued_requests > 0:
            first_request = self.request_queue[0]
            first_request_expiration = first_request.start_time + first_request.deadline

            batch_size = self.find_batch_size(queued_requests)
            if batch_size == -1:
                batch_size = self.max_batch_size
            batch_processing_time = self.batch_processing_latency(batch_size, first_request)

            self.log.debug(f'[Time: {self.simulator.clock}] FINISH_BATCH callback: current time: {clock}, first request '
                           f'starts at {first_request.start_time} and expires at {first_request_expiration}, '
                           f'time to process it will be {batch_processing_time} with batch '
                           f'size of {batch_size}, requests in queue: {queued_requests}')

            popped = False

            if clock + batch_processing_time > first_request_expiration:
                failed_request = self.request_queue.pop(0)
                self.simulator.bump_failed_request_stats(failed_request)
                self.increment_failed_requests()  # Track failure for success rate
                queued_requests = len(self.request_queue)
                popped = True
            else:
                first_request_expiring = False
            
        
        # Since requests have been popped from the queue, we need to generate an
        # SLO_EXPIRING event for the new request at the head of the queue
        self.generate_head_slo_expiring()

        return

    
    def generate_slo_expiring(self, event, time):
        ''' Call the simulator's handler for generating an SLO_EXPIRING
        event
        '''
        if event.id in self.slo_expiring_dict and self.slo_expiring_dict[event.id] == time:
            # We don't need to generate a new SLO_EXPIRING event since we already have
            # an event with the same expiration time (because batch size hasn't changed)
            return
        self.log.debug(f'[Time: {self.simulator.clock}] Generating SLO_EXPIRING event for request {event.id} '
                      f'to expire at {time}')
        self.simulator.generate_slo_expiring_event(time, event,
                                                   predictor=self,
                                                   executor=self.executor,
                                                   event_counter=event.id)
        self.slo_expiring_dict[event.id] = time
        self.event_counter += 1
        return
    

    def generate_batch_expiring(self, event, time):
        ''' Call the simulator's handler for generating a BATCH_EXPIRING
        event
        '''
        self.simulator.generate_batch_expiring_event(time, event,
                                                     predictor=self,
                                                     executor=self.executor,
                                                     event_counter=event.id)
        self.batch_expiring_set = True
        return

    
    def slo_expiring_callback(self, event, clock):
        ''' Callback to handle an SLO_EXPIRING event
        '''
        if self.busy is True:
            self.expiring_waiting = True
            return
        
        if self.batching_algo == 'nexus' or self.batching_algo == 'aimd' or self.batching_algo == 'infaas':
            self.log.debug(f'[Time: {self.simulator.clock}] SLO expiring event encountered, ignoring for task assignment: '
                          f'{self.task_assignment}, batching algo: {self.batching_algo}')
            return

        self.log.debug(f'[Time: {self.simulator.clock}] SLO expiring callback, Current clock: {clock}, event counter: '
            f'{event.event_counter}, slo_expiring_dict entry: {self.slo_expiring_dict[event.event_counter]}')
        if clock != self.slo_expiring_dict[event.event_counter]:
            # this means we have encountered an older SLO_EXPIRING callback
            # we do not need to handle it
            self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Encountered an older SLO_EXPIRING '
                f'event for request {event.event_counter}. Latest value: '
                f'{self.slo_expiring_dict[event.event_counter]}, Value in '
                f'current event: {clock}')
            return

        if len(self.request_queue) > 0 and self.request_queue[0].id != event.event_counter:
            self.log.debug(f'[Time: {self.simulator.clock}] Request at head of queue: {self.request_queue[0].id}, SLO_EXPIRING event '
                           f'received for request: {event.event_counter}. Previous request: '
                           f'{(event.event_counter in self.slo_expiring_dict)}')
            return

        if len(self.request_queue) == 0:
            # We might have already processed the request before reaching its
            # SLO EXPIRING
            return

        if self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'accscale':
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Trying to find appropriate batch size. '
                           f'Number of requests in queue: {len(self.request_queue)}, '
                           f'batch size returned: {batch_size}')
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'accscale':
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Trying to find appropriate batch size. '
                           f'Number of requests in queue: {len(self.request_queue)}, '
                           f'batch size returned: {batch_size}')
        elif self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'kalman':
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Trying to find appropriate batch size. '
                           f'Number of requests in queue: {len(self.request_queue)}, '
                           f'batch size returned: {batch_size}')
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'infaas':
            batch_size = self.infaas_batch_size
            if batch_size == 0:
                batch_size = 1
            
        elif self.task_assignment == TaskAssignment.CANARY and self.batching_algo == 'aimd':
            batch_size = self.aimd_batch_size
        elif self.task_assignment == TaskAssignment.INFAAS:
            if self.batching_algo == 'accscale':
                batch_size = self.find_batch_size(requests=len(self.request_queue))
                self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Trying to find appropriate batch size. '
                            f'Number of requests in queue: {len(self.request_queue)}, '
                            f'batch size returned: {batch_size}')
            else:
                batch_size = self.infaas_batch_size
                if batch_size == 0:
                    batch_size = 1
                    
        elif self.task_assignment == TaskAssignment.PROPOSED and self.batching_algo == 'kalman':
            batch_size = self.find_batch_size(requests=len(self.request_queue))
            self.log.debug(f'[Time: {self.simulator.clock}] slo_expiring_callback: Trying to find appropriate batch size. '
                           f'Number of requests in queue: {len(self.request_queue)}, '
                           f'batch size returned: {batch_size}')
        
        if batch_size == -1:
            # this can happen in two cases:
            # 1. if we added new requests while the predictor was busy processing another batch
            # 2. if the requests in batch were already more than max batch size when head
            #   SLO was generated
            self.log.warn(f'[Time: {self.simulator.clock}] slo_expiring_callback: find_batch_size returned -1')
            batch_size = self.max_batch_size
            return
        
        # if self.batching_algo is not 'aimd':
        self.log.debug(f'[Time: {self.simulator.clock}] Calling process_batch from slo_expiring_callback')
        self.process_batch(clock, batch_size)
        return
    

    def batch_expiring_callback(self, event, clock):
        if self.batching_algo == 'nexus':
            self.nexus_expiring_callback(event, clock)
        elif self.batching_algo == 'aimd':
            self.aimd_expiring_callback(event, clock)
        elif self.batching_algo == 'infaas':
            self.infaas_expiring_callback(event, clock)
        else:
            raise PredictorException(f'Unexpected batching algo: {self.batching_algo}')
    
    
    def nexus_expiring_callback(self, event, clock):
        ''' Callback to handle a Nexus BATCH_EXPIRING event
        '''
        if self.busy is True:
            return

        self.pop_while_first_expires(clock)

        if len(self.request_queue) == 0:
            self.log.debug(f'[Time: {self.simulator.clock}] no requests in queue, returning from nexus expiring callback')
            return
        
        if len(self.request_queue) >= self.max_batch_size:
            batch_size = self.max_batch_size
        else:
            batch_size = self.find_batch_size(len(self.request_queue))
        self.process_batch(clock, batch_size)
        return
    

    def aimd_expiring_callback(self, event, clock):
        ''' Callback to handle an AIMD BATCH_EXPIRING event
        '''
        # AIMD does not respond to BATCH_EXPIRING. If this functionality is changed,
        # this function will be implemented similar to nexus_expiring_callback()
        pass


    def infaas_expiring_callback(self, event, clock):
        ''' Callback to handle an INFaaS BATCH_EXPIRING event
        '''
        if self.busy is True:
            return
        
        
        if len(self.request_queue) == 0:
            return
        
        batch_size = min(self.infaas_batch_size, self.find_batch_size(len(self.request_queue)))
        if batch_size == -1:
            batch_size = self.infaas_batch_size

        self.process_batch(clock, batch_size)
        return
    

    def drop_expired_requests(self, clock):
        ''' Drop all expired requests from the queue
        '''
        drop_indices = []
        for i in range(len(self.request_queue)):
            request = self.request_queue[i]
            if clock > request.start_time + request.deadline * 2:
                drop_indices.append(i)

        dropped = 0
        for i in range(len(drop_indices)):
            drop_idx = drop_indices[i]
            request = self.request_queue.pop(drop_idx-dropped)
            self.simulator.bump_failed_request_stats(request)
            self.increment_failed_requests()  # Track failure for success rate
            dropped += 1
        return

    
    def generate_head_slo_expiring(self):
        ''' If any request is popped from the head of the queue and the queue has
        a new head, we need to generate an SLO_EXPIRING event for it to keep track
        of its expiry
        '''
        if len(self.request_queue) == 0:
            return

        first_request = self.request_queue[0]
        first_request_expiration = first_request.start_time + first_request.deadline

        while self.batch_processing_latency(batch_size=1, request=first_request) > first_request.deadline:
            if 'accscale' in self.simulator.model_assignment or 'accscale' in self.simulator.batching_algo:
                self.simulator.bump_failed_request_stats(first_request)
                self.increment_failed_requests()  # Track failure for success rate
                self.request_queue.pop(0)
                if len(self.request_queue) == 0:
                    return
                first_request = self.request_queue[0]
                first_request_expiration = first_request.start_time + first_request.deadline
            else:
                self.simulator.bump_failed_request_stats(first_request)
                self.increment_failed_requests()  # Track failure for success rate
                self.request_queue.pop(0)
                if len(self.request_queue) == 0:
                    return
                first_request = self.request_queue[0]
                first_request_expiration = first_request.start_time + first_request.deadline
                
                # Old code
                # raise PredictorException(f'Request cannot be processed even with batch size of 1')
        
        batch_size = self.find_batch_size(requests=len(self.request_queue))

        if batch_size == -1:
            batch_size = self.max_batch_size

        max_waiting_time = first_request_expiration - self.batch_processing_latency(batch_size, first_request)

        self.generate_slo_expiring(first_request, max_waiting_time)
        self.log.debug(f'[Time: {self.simulator.clock}] head: Generated SLO_EXPIRING event for request {first_request.desc} '
                      f'to expire at {max_waiting_time}')
        return

    
    def batch_processing_latency(self, batch_size, request):
        ''' Return the latency to process a batch of a given size
        '''
        self.log.debug(f'[Time: {self.simulator.clock}] batch_processing_latency()')
        self.log.debug(f'[Time: {self.simulator.clock}] Profiled latencies: {self.profiled_latencies}')
        self.log.debug(f'[Time: {self.simulator.clock}] Request desc: {request.desc}, qos_level: {request.qos_level}, '
                      f'profiled latency: {self.profiled_latencies[(request.desc, self.variant_name, batch_size)]}')
        processing_latency = self.profiled_latencies[(request.desc, self.variant_name, batch_size)]
        return processing_latency

    
    def find_batch_size(self, requests):
        ''' Find the appropriate batch size for a given number of requests by
        rounding up to the nearest bigger batch size
        '''
        batch_size_index = self.find_maximum_that_fills(requests)
        if batch_size_index >= len(self.batch_sizes_allowed):
            return -1
        else:
            batch_size = self.batch_sizes_allowed[batch_size_index]
            return batch_size

    
    def find_maximum_that_fills(self, requests):
        ''' Alternate way of finding an appropriate batch size. We select a
        batch size that gets completely filled up by the current queue,
        instead of rounding up to the nearest bigger batch size
        '''
        if requests == 0:
            return -1

        idx = 0
        batch_idx = 0
        while idx < len(self.batch_sizes_allowed):
            # We cannot exceed the maximum batch size in our search
            if self.batch_sizes_allowed[idx] > self.max_batch_size:
                return batch_idx

            if requests >= self.batch_sizes_allowed[idx]:
                batch_idx = idx
            else:
                return batch_idx
            idx += 1
        return batch_idx

    
    def binary_search_index(self, arr, number):
        ''' Finds the appropriate batch size for a given number of requests
        by rounding up to the nearest bigger batch size available.
        For example, if we support batch sizes of 2 and 4, a queue of 3
        requests will be given a batch size of 4 according to this.
        Note: This might result in lower throughput as we are increasing
        latency but finishing a smaller number of requests
        '''
        # Lower and upper bounds
        start = 0
        end = len(arr) - 1

        # Traverse the search space
        while start <= end:
            mid = (start + end) // 2
            if arr[mid] == number:
                return mid
            elif arr[mid] < number:
                start = mid + 1
            else:
                end = mid - 1
        # Return the insert position
        return end + 1
