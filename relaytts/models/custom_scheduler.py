from vllm.core.scheduler import Scheduler, SchedulerOutputs
from vllm.logger import init_logger
from vllm.sequence import SequenceStatus
from .spec_stopchecker import is_finished_stopped_with_stop
from .numbers import SPEC_BEAM_CANDIDATE_PRIORITY, WAITING_DEFAULT_PRIORITY

logger = init_logger(__name__)

class CustomScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        logger.info("Using CustomScheduler")
        super().__init__(*args, **kwargs)
        logger.info("CustomScheduler initialized with config: %s", self.scheduler_config)
        self.reset_telemetry()
        # self.prefix_aware_scheduling = False

    # def enable_prefix_aware_scheduling(self):
    #     self.prefix_aware_scheduling = True
    #     self.scheduler_config.policy = "priority"
    
    def schedule(self):
        # if self.prefix_aware_scheduling:
            # Re-sort waiting/running queues by priority if present
            # self.update_running_priorities_with_prefix()
        aborted_seq_groups = []
        for state_queue in [self.waiting, self.swapped]:
            for sg in state_queue:
                if is_finished_stopped_with_stop(sg.first_seq):
                    aborted_seq_groups.append(sg)
        for sg in aborted_seq_groups:
            logger.info(f"Freeing sequence {sg.first_seq.seq_id} from the waiting queue")
            sg.first_seq.status = SequenceStatus.FINISHED_STOPPED
            self.abort_seq_group(sg.request_id)
            self.free_seq(sg.first_seq)
            self._finished_requests_ids.append(sg.request_id)
        # logger.info("CustomScheduler schedule with policy: %s", self.scheduler_config.policy)
        result = super().schedule()
        self._record_schedule(result[1])
        return result

    def reset_telemetry(self):
        """Start a request-scoped telemetry window."""
        self._telemetry_steps = []
        self._telemetry_request_ids = set()
        self._telemetry_preemptions = 0
        self._telemetry_preemptions_by_request = {}
        self._telemetry_pending_recompute = set()
        self._telemetry_recompute_passes_by_request = {}
        self._telemetry_recomputed_tokens = 0
        self._telemetry_sbe_boundary_hits = 0

    def telemetry_snapshot(self):
        preemptions_by_request = dict(self._telemetry_preemptions_by_request)
        return {
            "execution_steps": len(self._telemetry_steps),
            "execution_groups": sum(
                step["scheduled_groups"] for step in self._telemetry_steps
            ),
            "execution_group_counts": [
                step["scheduled_groups"] for step in self._telemetry_steps
            ],
            "batched_token_counts": [
                step["batched_tokens"] for step in self._telemetry_steps
            ],
            "prefill_group_counts": [
                step["prefill_groups"] for step in self._telemetry_steps
            ],
            "unique_requests": len(self._telemetry_request_ids),
            "peak_scheduled_groups": max(
                (step["scheduled_groups"] for step in self._telemetry_steps),
                default=0,
            ),
            "preemptions": self._telemetry_preemptions,
            "preemptions_by_request": preemptions_by_request,
            "recompute_passes_by_request": dict(
                self._telemetry_recompute_passes_by_request
            ),
            "recomputed_tokens": self._telemetry_recomputed_tokens,
            "observed_waves": max(
                (
                    count + 1
                    for count in self._telemetry_recompute_passes_by_request.values()
                ),
                default=1 if self._telemetry_request_ids else 0,
            ),
            "sbe_boundary_hits": self._telemetry_sbe_boundary_hits,
        }

    def record_sbe_boundary_hit(self) -> None:
        self._telemetry_sbe_boundary_hits += 1

    def _record_schedule(self, outputs):
        groups = list(outputs.scheduled_seq_groups)
        self._telemetry_steps.append({
            "scheduled_groups": len(groups),
            "prefill_groups": outputs.num_prefill_groups,
            "batched_tokens": outputs.num_batched_tokens,
        })
        self._telemetry_request_ids.update(
            group.seq_group.request_id for group in groups
        )

        # Recomputation prefills are real model work. With chunked prefill
        # disabled they complete in one scheduling step; retain the request for
        # another step only when the scheduler explicitly emits a partial chunk.
        for group in groups[:outputs.num_prefill_groups]:
            request_id = group.seq_group.request_id
            if request_id not in self._telemetry_pending_recompute:
                continue
            self._telemetry_recompute_passes_by_request[request_id] = (
                self._telemetry_recompute_passes_by_request.get(request_id, 0) + 1
            )
            self._telemetry_recomputed_tokens += group.token_chunk_size
            if group.token_chunk_size >= group.seq_group.get_num_uncomputed_tokens():
                self._telemetry_pending_recompute.discard(request_id)

    def _preempt(self, seq_group, blocks_to_swap_out):
        request_id = seq_group.request_id
        result = super()._preempt(seq_group, blocks_to_swap_out)
        self._telemetry_preemptions += 1
        self._telemetry_preemptions_by_request[request_id] = (
            self._telemetry_preemptions_by_request.get(request_id, 0) + 1
        )
        if result.name == "RECOMPUTE":
            self._telemetry_pending_recompute.add(request_id)
        return result

    # def update_running_priorities_with_prefix(self):
    #     # Only update running group priorities based on current tokens
    #     running = [sg for sg in self.running if not sg.is_finished()]
    #     if not running:
    #         return
        # Get current tokens for each running group
        # tokenized_seqs = []
        # for sg in running:
        #     tokens = sg.first_seq.get_output_token_ids()
        #     tokenized_seqs.append(tokens)
        # from search.utils import assign_prefix_priorities
        # prefix_priorities = assign_prefix_priorities(tokenized_seqs)
        # # Find min waiting priority (or set to a large value if none)
        # waiting_priorities = [sg.priority for sg in self.waiting if sg.priority is not None]
        # min_waiting_priority = min(waiting_priorities) if waiting_priorities else WAITING_DEFAULT_PRIORITY
        # # Offset running priorities to always be higher than waiting
        # for i, sg in enumerate(running):
        #     sg.priority = min_waiting_priority - len(running) + prefix_priorities[i]
