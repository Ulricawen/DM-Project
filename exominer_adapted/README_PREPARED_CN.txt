2026-11-25：同子集22标量RF基线已完成，详见FEATURE_SOURCES_AND_BASELINE_CN.txt；下文保留准备过程说明。

最新状态：普通PowerShell训练已完成；当前结果及异常以RESULTS_CN.txt为准。下文保留准备阶段的方法细节。

本轮输入与模型代码说明（2026-11-24）

目前完成了什么
- 为已核对的596个事件补充公开TCE诊断量。
- 从原有压缩包生成多路曲线，未重新下载光变。
- 512个事件通过本轮曲线覆盖筛选，来自390颗恒星。
- 训练/五折部分：403个事件（281个行星、122个假阳性），312颗恒星。
- 测试部分：109个事件（77个行星、32个假阳性），78颗恒星。
- 同一颗恒星不跨训练/测试，不跨CV折。
- 已生成5折和最终训练/测试的处理后数组及各自参数。
- 输入验证通过；模型代码已通过语法检查，已在普通PowerShell通过前向/反向检查并完成正式训练。

对原版的定位
这是ExoMiner 2022 Figure 9结构的课程适配实现，不是严格的原版全流程复现，更不是2026年最新SOTA性能的证明。
保留全轨道/局部光度、全轨道/局部质心、奇偶共享卷积后相减、次食六路分支，结合22个标量。全轨道301点，局部31点；卷积核6，滤波器16/32/64，全轨道池8、局部池6，池步长1，分支FC4，主干4层FC128及0.03 dropout。学习率6.73e-5。
输入中奇偶分别存两组31点，进入同一个共享卷积分支，并非两个独立网络。

必须保留的差异说明
1. 仅使用现有约单季度曲线，和原论文多季度数据不同。
2. CSV缺少WCS/季度旋转信息，采用3.98角秒/像素的平面近似估计凌星源位移，没有完成论文的精确天球坐标转换；不能把这项近似称为原版质心输入。
3. 使用目录TCE周期/历元定位，不使用先前BLS周期；这是候选事件核验任务，不是从未知曲线盲搜行星。
4. 采用分段样条去趋势，间隔>0.75天处分段，保护主凌星后插值；在1/2/4/8天结点间隔中按BIC选拟合。保护窗口半宽解释、样条细节、空bin线性插值是明确的实现选择。
5. 次食位置和统计量来自目录。本轮没有实现原论文中双星互为主/次食事件的修正步骤。次食可能不是独立天体食事件。
6. 恒星参数取公开累计KOI表，未逐项重建原文的恒星参数修订版本。
7. PyTorch实现使用valid卷积和池化、按通道PReLU。与原文Keras在边界及参数共享细节上可能有差别，不能称逐参数完全一致。
8. 用原有5折、单种子和验证集早停适应课程规模，未复现论文的BOHB搜索、10折与多模型集成。
9. 公开诊断量使用完整任务数据，而曲线是短窗口。它们不是只从当前窗口计算的诊断，因此实验不能声称所有输入都只依靠94天数据。

预处理与质量检查
- 光度使用PDCSAP，排除非有限值、非正光度和非零sap_quality。重复时间取中位数。
- 分箱取中位数，保留每bin点数；空bin仅在本事件内插值。
- 全轨道和局部光度分别按深度缩放；奇偶联合缩放，保留相对深度；次食按主/次深度的较大值缩放。
- 需要各路至少80%原始bin有观测，并有至少2个预测凌星窗口各3个干净光度点。本轮84个事件因观测覆盖不够被排除。
- 这些筛选按预先设定的观测条件执行，不看预测成绩，但结果适用于筛选后样本，不能代表全部原始样本。
- boot_fap负值视为无效；0设为1e-300后log10。无效的非负量转缺失。金属丰度、次食深度和比较统计量等有意义的负数保留。
- 每折只用训练部分拟合中位数填补、(x-训练中位数)/训练标准差并clip到[-20,20]；这不是RobustScaler，也不是用平均值居中的标准zscore。
- 质心标准差也只从各折训练部分计算。其他曲线缩放是本事件内处理。
- 人工注入深度0.01，处理后测得0.009998，主凌星未明显被抹掉。
- 修改所有留出样本的值不会改变训练预处理参数；此项检查已通过。

模型训练脚本
run_exominer_adapted.py：使用上述六路分支；普通BCE损失，batch32，最大60轮、耐心12轮。各折用验证AP早停并保存最佳权重。最终轮数取5折最佳轮数中位数，然后全训练集重训，测试集不参与早停或选阈值。阈值固定0.5。
首次先运行--smoke-test，检查前向、损失和反向梯度；通过后再运行正式训练。当前应用的PyTorch DLL加载曾被系统应用控制拦截，需在普通PowerShell执行，本次训练已完成。
数据规模较原文小，参数量不等于能学好；暂不保证性能。

运行方式（普通PowerShell，不需要安装）
& 'D:\Programs\Python314\python.exe' -B 'F:\Kepler_Project\DM_Project_fixed_2026-11-24\exominer_adapted\run_exominer_adapted.py' --smoke-test
看到passed为true后运行：
& 'D:\Programs\Python314\python.exe' -B 'F:\Kepler_Project\DM_Project_fixed_2026-11-24\exominer_adapted\run_exominer_adapted.py'
依赖沿用D盘Python及F盘deps。脚本内将TEMP、TMP、Torch和绘图缓存设在F盘。

后续输出
training_run目录：每折history、weights、predictions、cv_metrics、cv_summary、OOF预测；最终history、weights、test_predictions、test_metrics、test_evaluation.png及完成标记。
smoke_check目录：smoke_result.json。只有实际通过才写passed=true。
正式训练结果已保存于training_run，详情见RESULTS_CN.txt。

解释未来成绩时注意
- 测试正类比例77/109约70.6%，全预测行星的准确率已是70.6%；常数概率的AP也等于这个比例。不能把70%准确率当很强。
- AP=average precision，不是梯形积分的PR-AUC。输出明确用average_precision命名。
- 应在相同事件子集与相同输入范围上重新跑RF等基线，不能直接比较旧的117颗恒星测试成绩。
- 同星多事件相关，后续置信区间应按恒星重采样；当前单次试验不能断言显著优于其他模型。
- 原测试集历史上已查看过，不能说它是从未触及的新测试集。

文件位置
prepared_inputs/manifest.csv：数组行顺序、标签和分组元数据；元数据禁止进模型。
prepared_inputs/scalars_unscaled.csv：22项原始标量，含缺失值，无标签和ID。
prepared_inputs/views_unscaled.npz：每事件形状归一化后的曲线、点数和未跨样本标准化的标量；unscaled指尚未拟合训练总体的标准化，并非曲线毫无处理。
prepared_inputs/folds/fold_0.npz至fold_4.npz：对应折的train_与eval_数组，eval_为该折验证。
prepared_inputs/folds/final_train_test.npz：train_为全部403个训练事件，eval_为109个最终测试事件。
prepared_inputs/folds/*_preprocessor.json：各次拟合的参数及其训练事件列表。
prepared_inputs/view_quality_audit.csv：596个候选事件通过/排除详情。
prepared_inputs/input_examples.png：固定规则选择的训练样例，不是模型结果。

来源
https://arxiv.org/html/2111.10009v2 （算法1-4、图9）
https://exoplanetarchive.ipac.caltech.edu/docs/API_tce_columns.html
https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html
