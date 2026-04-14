# ========================  This is the config for evaluation  =========================
# ======================================================================================


# set True if you want to evaluate API model, set False for vllm inference model
use_api = False

# set to be True if you just want to evaluate the model's one-shot coding accuracy, set False if BoN performance is also wanted
single_eval = False

# dataset you can directly use for evaluation: CodeContests_test, LiveBench, LiveCodeBench, Codeforces, MBPP
dataset = "MBPP_stdio"

# number of codes (k_code) and unit tests (k_case) generated for each task.
# 论文 Table 1 为 BoN 16×16；显存/时间紧可先用 4×4，并与 scale_tuple_list 保持一致。
k_code = 16
k_case = 16

# the BoN setting (num_code, num_case) you want to test, num_code <= k_code and num_case <= k_case.
scale_tuple_list = [(16, 16)]

# how many parts the execution tasks are divided into (too small may get stuck),
# should be proportion to k_code * k_case.
num_chunks = 256

# False：单测生成 prompt 中带公开 example（CURE readme 允许）；有利于 BoN 选码与 I/O 格式一致。
no_example = False

# True：对齐论文附录 C.1——不向题面追加 public_stdio_layout_hint，代码 prompt 不附加 special_requirements。
# 用于与 Table 1 的 prompt 分布对照；默认 False 保留当前仓库的 I/O 说明与 ```python 抽取约束。
repro_paper_appendix_c1 = False

# max ground-truth unit test we can use for evaluation here
max_test = 8

# if output process for execution (sometimes execution may take a very long time, such like LiveCodeBench, given its long time limit)
exe_verbose = True

# set True by default here, no need to change
is_final_eval = True

# set False by default, unless for some specific deepseek models (like coder models)
trust_remote_code = False





# ======================== config for vllm inference model (use_api = False) ========================


# vllm model name
pretrained_model = "/NAS/huangkx/yhpi/model_merge/3D-manifold-based-merge/artifacts/merge_three_experts/merged-hf-model"

# maximum number of tokens the vLLM engine can handle in a single sequence
max_model_len = 20000

# max token model can generate for each query
max_generation_token = 8000

# inference temperature
temp = 1.0

# 与 CURE 论文中 vLLM rollout 描述对齐：temperature=1、top_p=1；top_k=-1 表示不按 vLLM 默认截断词表
vllm_top_p = 1.0
vllm_top_k = -1

# GPU usage for vllm inference, [[0]] represents one engine with one GPU;
# [[0, 1], [2, 3]] represents two engines each with 2 GPUs.
# 默认给出单卡配置，按需改成多卡/多引擎。
gpu_groups = [[3]]















# ======================== config for API inference model (use_api = True) ========================


# api_key and base_url
api_key = "Your API Key"
base_url = "Base URL, For Example, https://api.openai.com/v1/chat/completions"

# api model name, such like "gpt-4o", "deepseek-chat"
api_model_name = "gpt-4o-mini"

# temperature
api_temperature = 1.0

# max inquiries submitted at one time
max_workers = 20

# if it's OpenAI's model, and your account is available for batch inference, recommend setting this to be True, it's cheaper
use_openai_batch_api = False

# max token can generate for each task
max_tokens = 2500

# the request per minute limit for your API
rpm_limit = 100













# ======================= the prompt for code generation and unit test generation ============================
# 代码生成 User 段与论文附录 8.1 一致；{{problem}} 由 eval 可含公开 I/O 布局；{{special_requirements}} 为仓库抽取格式所需补充。

system_prompts = """<|im_start|>You are a helpful assistant help user solve problems. \
<|im_end|>\n<|im_start|>User: You need to think first then write {{language}} script. Use input() to input and print() to output. This is the problem:\n{{problem}}\n{{special_requirements}} <|im_end|>\n<|im_start|>Assistant: """

# 单测段与附录 8.1 同序；补 {{example_intro}} 与 stdin 行语义。
system_case_prompts = """<|im_start|>You are a helpful assistant help user generate test examples for coding tasks. \
<|im_end|>\n<|im_start|>User: Given a coding task, instead of providing the final script, your task is to generate a new test example (both input, output and explanation). This is the problem:\n{{problem}}\n
{{example_intro}}
For stdin/stdout tasks, **Test Input** must be newline-separated lines; each line is exactly one input() read (same as any public example above).
You need to provide a new test example. A good test example should be completely accurate and conform to the problem’s format requirements, while also possessing enough discriminative power to distinguish correct code from incorrect code. Before providing a test example, you must think carefully and reason step by step to derive an input and output you are very confident are correct. For example, start by designing an input you can reliably handle, then compute the output step by step. If you're unsure about the output, revise or re-design the input to ensure accuracy. Directly providing input/output pairs without this process is discouraged, as it often results in low accuracy. Finally, after completing these previous thinking and derivation steps (you should not write the final test example unless you have gone through these steps very thoroughly), you MUST put your final test example in the following format:
**Test Input:**\n```\ninput here\n```\n\n**Test Output:**\n```\noutput here\n```\n\n**Explanation:**\n\nexplanation here.\n <|im_end|>\n<|im_start|>Assistant: """

# 附录 8.1 未要求 fenced code；本仓库 eval 依赖 ```python 抽取。短约束贴合论文「减少 formatting error」的动机。
special_requirements = """Obey any public stdin/stdout layout already in the problem (same input() line count and line-wise shape).
Output only the required answer; no prompts, labels, or debug text. Match spaces/newlines; for integer results avoid unnecessary trailing .0.
Put the full program in exactly one ```python ... ``` block; no text outside that fence."""








