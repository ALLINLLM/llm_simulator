整理一份汇报材料包含以下内容：

任务规划(数字越小，优先级越高)
1、性能分析：
    ● 算子级roofline建模（评估指标macutils，BWutils），基于两种模式（算法模式：评估理论性能；最优实现模型：硬件可实现的峰值性能）
    ● 模型级建模：通用建模选择的模型，根据指定任务的ISL+OSL，给出理论的最优的部署方案和对应的TTFT和TPOT，TPS等指标；给出热点算子分布，和对应输入输出信息，用于算子前期测试验证；（谭健先对齐）
    详细介绍本项目：
        介绍项目功能(模型建模，多并行方案选择等)
        并展示项目的分析结果analyze，profile，search（以dp，tp，pp，sp，cp，ep的为例分析qwen和deepseek v3.2模型）的excel和graph.dot,主要引用/home/pearson/workspace/llm_simulator/out/analyze_cp和/home/pearson/workspace/llm_simulator/out/analyze_parallel两份项目；

2、选型模型(qwen(small：qwen3-0.6，large：qwen-4)，glm5.3, deepseek-v4.1，kimi-k3.2，含盖mlp， moe， loop transformer， sparse， gdn等多种模型结构)（相关算子整理（aten，triton， cuda(自定义)，第三方库(flashinfer，deepgemm，deepep等)），部署方案(并行方式：DP|TP|PP|EP|CP|SP， 分离方式：EPD|PD|AFD)），是否考虑扩散模型（wan3.0或者sd3）？

3、框架支持（基于amd调试，试运行）：
    ● vllm（vllm-omni）把所有的feature验证，支撑准备依赖
    ● sglang (sglang omni)

4、分离式部署：
    ○ kv cache管理
    ○ transfer后端支持（mooncake | NIXL）等

把生成的结果放到/home/pearson/workspace/llm_simulator/examples/task/report中
