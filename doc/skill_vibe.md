1、基于vllm｜sglang框架分析模型的部署，建立一个模型的建模分析，支持不同的并发方式，和框架的优化方式如chunk prefill
2、支持不同的GPU后端配置设置不同的算力和带宽（枚举例子910B，H20，H200， B200），支持配置cpu的调度开销；
3、支持指定model path,如未查询到，通过指定hugging face或者modelscope直接联网下载，不用全部下载，只需要下载模型配置config.json；
4、把相关的代码生成到./中，并且打包成一个wheel项目；
5、要保留模型的图形结构，支持infershape校验，支持dump图形结构核查单卡的模型部署结构和算子的输入输出shape合dtype；