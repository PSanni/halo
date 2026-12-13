"""Halo's environmental GRPO script with the search_agent environment registered.

    torchrun --nproc_per_node=1 search_agent/train_search.py search_agent/grpo_search_qwen3_4b_full.yaml
"""

import scripts.training.grpo.environmental as halo_script
import search_agent.env  # noqa: F401  registers environment_type "search_agent"
from halo.entrypoints.script import with_distributed_teardown

if __name__ == "__main__":
    with_distributed_teardown(halo_script.main)()
