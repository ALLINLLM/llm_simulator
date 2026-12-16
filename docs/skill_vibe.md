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