> 需求原文记录。需求 39–41 的使用入口：[硬件后端](feature/backend/README.md) · [场景与校准](feature/config/README.md) · [专题索引](feature/README.md) · [对外培训](training/README.md)。

1、基于vllm｜sglang框架分析模型的部署，建立一个模型的建模分析，支持不同的并发方式，和框架的优化方式如chunk prefill
2、支持不同的GPU后端配置设置不同的算力和带宽（枚举例子910B，H20，H200， B200），支持配置cpu的调度开销；
3、支持指定model path,如未查询到，通过指定hugging face或者modelscope直接联网下载，不用全部下载，只需要下载模型配置config.json；
4、把相关的代码生成到./中，并且打包成一个wheel项目；
5、要保留模型的图形结构，支持infershape校验，支持dump图形结构核查单卡的模型部署结构和算子的输入输出shape合dtype；
6、修正graph.dot构建的图中显示的结果，箭头反向指定，上一个operator的输出，指向下一个消费上一个输出的operator；
7、把graph.dot中embeding输出的tensor x和residual_add输出的tensor x分开命名，以便区分区分attn和mlp的串联模式；并且dump要dump所有的层数信息，详细展示第一层，其他层进行折叠显示层x num_hidden_layers；
8、修复graph.dot中resid_mlp中residual_add的输出两个tensor都执行的是other layers folded layer中，其输出的两个tensor同时指向norm_final；
9、graph.dot中多层layer展开是中间输出的tensor，多层信息没有，全部共用了同一个，导致多层不是串行形式，tensor name也需要带上layer信息；
# glm 5.4优化
10、考虑支持fp8量化的模型的权重大小变化和deepseek R1，V3.2，V4非标准transformer结构模型的模型构建和权重统计和激活参数统计；
11、同时考虑模型结构的搭建实现参考vllm或者sglang的实现，获取对应的模型搭建，最好参考vllm和sglang把模型拆分成模型层，layer层，算子层，并行配置，硬件配置，采样配置等等,并行方式增加sp， cp(PCP, DCP), dp，ep；
12、修正融合attn中的几个attn_score, attn_score_softmax, attn_v,还有gate up合成一个；修改Operator为OperatorSpec，优化OperatorSpec， LayerSpec， ModelSpec到Graph中集成使用（graph/ir.py）
13、权重计算需要支持不同的ops的权重的数据类型混合的场景（部分是bf16,fp16, fp8等）；
14、校准moe模块的算子和所有算子的infershape功能；把所有的算子，layer和model注册管理独立出来，
15、把这儿的layerspec改成decodelayerspec命名，然后参考vllm和sglang把所有的矩阵乘使用linearlayer封装，承载weight和权重并行切分，还有其他的normalizelayer，ropelayer,vocabembeddinglayer, parallellmlayer等也是类似
16、根据src/llmsim/graph/layers和src/llmsim/graph/ops把拆分独立出来，并且修正其调用。把算子归类为少数的ops_dtype,使用实例name进行不同的实例区分,infer_shape推导输出shape，infer_flops计算理论计算操作数， infer_memory计算理论访存量。
17、修正把模型评估计算操作数和显存使用，layerspec进行管理model的weight，并获取计算模型权重部分。
18、清理项目中的冗余代码，和完善相关的项目结构，完善成一个干净的项目；
19、参考当前的实现的GenericProfile和qwen2.5_7B模型扩展支持实现deepseek V3 V3.2和v4和v4.1 和GLM5.2模型, 全部按照最优设计实现完成，不用咨询用户；

20、修复fp8量化方式，如果带fp8量化的话，在linearlayer的op_spec方法中插入一个quantop（输入是x_input, 输出是x_quant）在quantmatmulop(输入是x_quant, x_scale, weight_quant, weight_scale)前面,同时MixtureOfExpertsLayer也进行相关修正支持fp8量化；
21、增加一个强约束规则weight必须挂在在layerspec类下，并且必须带有计算算子operator操作，不能使用_WeightsOnlyLayer；
22、deepseek v32中测试部分算子和tensor的连线是两根重复的修复；
23、按照当前的deepseek v4和v3.2的实现修正deepseek v4.1 和GLM5.2模型；
24、修复并行策略tp， pp, sp, cp(pcp,dcp), ep，dp并行方式，嵌入到layer中再到算子

25、把权重的量化scale统一放到layerspec层中，随着weight一起管理；删除modelspec中add_scale_tensor函数
26、MixtureOfExpertsLayer中把shared expert和router experts融合到一起，包括权重部分
27、MixtureOfExpertsLayer中# topkop
        topk_ids = f"{self.name}_moe_topk_ids"
        topk_weights = f"{self.name}_moe_topk_weights"
        topk = create_operator(f"{self.name}_moe_topk", "topk",
                                         [self.inputs[1]], [topk_weights, topk_ids], attrs)内容，先对专家选择；

28、在现有的基础上增加一个baseArchProfile，支持通用的model评估，不需要再进行模型结构搭建；
29、修复并行策略tp， pp, sp, cp(pcp,dcp), ep，dp并行方式，嵌入到layer类中，进行权重切分，和在对应layer类中插入对应的通信算子(allreduce, allgather,send,receiv,dispatch,combind,reducescatter)，并且把所有的通信算子集中到communication_operator.py文件中管理；


# gpt-6.3-astra
30、第二个任务：完成上一个任务后评估修改当开启chunk prefill后pp并行优化中多流水重叠后的性能计算表达整理；第三个任务：prefill和decode分两个阶段进行分析，可以分别制定不同输入并发数和输入句长；第四个任务：做一个自动搜索推荐部署配置功能模块，当制定max_ttft, max_tpot, promts长度时，可以在指定ranks(world_size范围内)搜索出prefill和decode在分离部署或者非分离部署下最少的rank部署方案，和最优的ttft或tpot或tps等多个维度（推理性能指标）部署方案，如果PD分离的场景还需要给出最有的分离部署PD实例的配比，及其配比规则；
31、量化模型中权重部分的scale部分dtype错误的，当前是weight是一样的，fp8量化下，scale的dtype应该是fp32；
32、excel中的计费精度是表示什么和输入输出的dtype有什么区别；
33、把sp并行模块支持嵌入到模型层，不要放到profile；



需求 34：CP 并行模块完整嵌入模型层（P0）
        移除独立于 Graph 的 Transfer 通信计划。
        将 14 种 PCP/DCP 通信操作转换为正式的模型算子。
        引入执行上下文 ExecutionContext。
        统一 Attention、KV Cache、Indexer 的运行时 Shape 推导。
        移除 Profile 中的通信 Anchor 匹配和临时 Shape 修改。
        统一 Graph 和 Profile 通信次数、流量统计。
需求 35：统一 Operator 数学计算与访存语义（P1）
        将 RMSNorm、LayerNorm、SiLU、GELU、RoPE、Quant 等计算公式下沉到对应算子。
        统一 Embedding 访存计算。
        移除 Profile 对 infer_flops() 和 infer_memory() 的直接覆盖。
        将 MoE 专家负载计算触发下沉到 Router/Dispatch。
需求 36：统一并行布局与显存估算（P1）
        SP 激活显存根据实际模型布局计算。
        统一 PCP/DCP 的 KV Cache 切分接口。
        修复未发生 SP 切分却减少激活显存的问题。
        为后续 Tensor 生命周期显存峰值建模预留接口。
需求 37：统一模型并行合法性校验（P1）
        移除 Search 内部架构专用判断。
        由模型 Profile 提供统一并行合法性接口。
        保证 Analyze、Profile、Search 共用同一套模型约束。

38、建议后续进一步优化的地方：主要是模块内部的粒度问题。
        优先级	模块	后续建议
        P1	base_layer.py	接近 950 行，可进一步拆分 Linear、Attention、MoE、Embedding 和通用 Decoder 模板
        P1	deepseek_layers.py	按 MLA、Indexer、V4 Sparse、mHC 拆分层实现
        P2	search.py	后续按候选生成、约束过滤、目标排序拆分
        P2	stats.py	与 statistics.py 命名过于接近，可进一步明确为权重统计模块

39、调整/home/pearson/workspace/llm_simulator/src/llmsim/backends和/home/pearson/workspace/llm_simulator/src/llmsim/config两个目录的内容，把和硬件相关的配置和设置统一归纳到/home/pearson/workspace/llm_simulator/src/llmsim/backends，把非硬件关联的配置设置放到/home/pearson/workspace/llm_simulator/src/llmsim/config；
40、更新所有的项目文档；
41、准备一份项目的介绍和使用文档，用来对外培训和介绍推广，描述其使用优势，整理放到/home/pearson/workspace/llm_simulator/docs/training，最好多加一些原理和枚举一下例子；



文本任务：
1、整理一下当前项目内容，./llm_simulator/README.md检查是否有需要更新和补充的内容，把文档进行更新；
2、分别把模型，算子，layer，并行，自动部署搜索，profile，不同的后端平台(NIVDIA GPU, AMD GPU, ASCEND NPU)整理成相关的介绍使用文档，存放到./llm_simulator/docs/feature目录中并按类管理
