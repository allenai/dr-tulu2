"""Build the search environment with the online reward used by the training recipes."""

from pathlib import Path

from drtulu2.environment import ASSETS, BrowseCompEnvironment, _build_environment
from drtulu2.training.data import _load_dataset
from drtulu2.training.judging import BrowseCompJudgeRubric, rollout_truncated
from drtulu2.training.messages import _has_tool_calls, _message_content
from drtulu2.training.rubric_judging import GroupedRubricJudge


def config_asset(path):
    return str(ASSETS / "configs" / Path(path))


def load_environment(
    dataset, split, prompt, tools, judge_mode, judge_model_path, judge_server_url,
    judge_timeout, judge_max_retries, tool_stderr_penalty, missing_final_answer_penalty,
    judge_prompts_path=None, judge_policy_model="Qwen/Qwen3.5-4B", judge_seed=42,
    judge_sampling=None, judge_max_concurrent_requests=16, dataset_name=None, **kwargs,
):
    if tool_stderr_penalty < 0 or missing_final_answer_penalty > 0:
        raise ValueError("Expected a nonnegative tool stderr cost and a nonpositive missing-answer reward")
    prompt = {key: config_asset(value) for key, value in prompt.items()}
    tools = {key: dict(value) if isinstance(value, dict) else value for key, value in tools.items()}
    for tool in tools.values():
        if isinstance(tool, dict) and "description_path" in tool:
            tool["description_path"] = config_asset(tool["description_path"])
    judge_options = dict(model=judge_model_path, base_url=judge_server_url,
                         timeout=judge_timeout, max_retries=judge_max_retries)
    grouped = judge_mode == "grouped_rubrics"
    if grouped:
        rubric = GroupedRubricJudge(**judge_options, prompts_path=config_asset(judge_prompts_path),
                                    sampling=judge_sampling, max_concurrent_requests=judge_max_concurrent_requests)
    elif judge_mode == "extract_then_judge":
        rubric = BrowseCompJudgeRubric(
            **judge_options, policy_model=judge_policy_model, seed=judge_seed,
            prompts_path=config_asset(judge_prompts_path) if judge_prompts_path else ASSETS / "prompts/browsecomp-judge.json",
        )
    else:
        raise ValueError(f"Unsupported training judge mode: {judge_mode}")

    async def tool_stderr_penalty_reward(state):
        count = state.get(BrowseCompEnvironment._MODEL_CAUSED_TERMINAL_STDERR_COUNT_STATE_KEY) or 0
        return -tool_stderr_penalty * int(count)

    async def missing_final_answer_penalty_reward(completion, state):
        if not completion or _has_tool_calls(completion[-1]) or rollout_truncated(state):
            return missing_final_answer_penalty
        return 0.0 if _message_content(completion[-1]).strip() else missing_final_answer_penalty

    rubric.add_reward_func(tool_stderr_penalty_reward)
    rubric.add_reward_func(missing_final_answer_penalty_reward)
    rows = _load_dataset(dataset, split, prompt["template_path"], dataset_name, grouped_rubrics=grouped)
    return _build_environment(dataset, prompt=prompt, tools=tools, prepared_dataset=rows, rubric=rubric, **kwargs)
