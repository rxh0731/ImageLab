# OCR引擎选型与正式接入验证

日期：2026-11-21。本次已经接入正式代码，并完成真实模型和桌面工作线程验证。

## 结论及适用范围

选择 **PaddleOCR PP-OCRv6 Medium识别模型 + ONNX Runtime CPU推理**，替换原来的rapidocr_onnxruntime 1.2.3及其默认PP-OCRv3模型。

选择依据是本机字帖实测、繁体及异体字覆盖、Windows离线部署可行性和耗时。此选择是本项目当前样本下的结论，不是对所有碑帖、古籍、书体的普适排名。PaddleOCR-VL-1.6有古籍识别优势，但属于更重的文档视觉语言模型；本轮没有在本机对它做性能比较，也没有把它接入后台。

## 对比方法与结果

模型均从RapidAI官方发布地址下载，逐个核对官方SHA-256。使用同一批候选框、同样的BGR白底输入、[3,48,320]归一化和CTC解码进行对比。关闭文字方向分类，不旋转正立单字。

输入为谢福平金刚经-600/processed中的001至008 PNG，另外加入002 TIF以检查不同分辨率。共9份输入、63个单字区域；其中002包含重复字形。参考文字依据图片目视标注，严格区分衆与眾、日与曰，不把语义相同的字形替代视为完全一致。这个小样本只能用于工程选型。

| 同一识别输入方式 | v6 Medium与参考一致 | v5 Server与参考一致 |
| --- | ---: | ---: |
| 去外部透明区，按比例留白 | 60/63 | 58/63 |
| 完整候选区域留白 | 60/63 | 56/63 |
| 去外部透明区，居中方形留白 | 60/63 | 58/63 |

同一批方形输入的记录耗时约为v6 42.78秒、v5 106.86秒，只包含该轮识别调用。部分计时与其他验证任务并行执行，不能据此作严格硬件基准或通用倍速承诺。

v5 Server在多个输入下把衆输出为眾；v6更适合保留本样本的实际字形。两者都有难字，不能直接把最高分当作可靠结果。

正式实现以方形留白输入为主，只对分数低于0.90或非单字结果，用完整区域留白、紧裁切留白复核。不确定的竞争字只有分数提升超过0.04才替换主候选，避免微小评分波动反复改变异体字。接受阈值为0.50，非单个CJK字符或低分结果保持未识别。

正式流程复测63项：**62项与参考一致，1项未识别**，未识别项为005的第6个字（参考为虛）。此结果包含上述样本驱动的输入策略选择，不是独立测试集准确率。源图RGBA在识别前后逐字节检查相同。

关键结果：

| 文件 | 正式识别结果 | 第3字评分 |
| --- | --- | ---: |
| 002 PNG，1274×3632 | 一、切、衆 | 0.7632 |
| 002 TIF，2548×7265 | 一、切、衆 | 0.6774 |
| 003 PNG | 語、者、不、此、法、元、布、施、如、行、布、施 | 12字均接受 |

没有设置按文件名、字序替换文字的规则，也没有把泉直接替换为衆。新模型直接输出繁体与异体字，不再调用旧的固定繁体替换表。

## 接入及部署

- `app/ocr.py`固定模型名称、地址和SHA-256，直接调用ONNX Runtime，不再借用旧RapidOCR默认模型。
- 模型：`models/ocr/PP-OCRv6_rec_medium.onnx`，76,629,984字节。
- SHA-256：`eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b`。
- 输入为3通道BGR，保持宽高比例缩放至高48像素，按官方方式归一化至[-1,1]，右侧补零，最小宽320像素。
- 模型内置字典18708项，含衆、眾及扩展汉字；输出18710类包含CTC空白及空格。初始化核对输入、输出、字典尺寸。
- 新解码器按CTC去空白、合并重复，分数只平均实际输出字符，修复旧库单字分数被额外零值稀释的问题。不同模型内部评分不能直接当作相同准确率。
- 模型进程内复用，每批4个识别输入；只对不确定项做额外推理。
- 模型首次下载在后台工作线程进行，显示进度，通过校验后原子安装。之后离线工作；本机已经完成安装。
- 下载、校验、初始化、推理异常均传递到中文错误对话框，禁止静默退回旧引擎。
- 识别成功自动设为已确认，可手动修改或双击切换状态；识别过程不改变导出的RGB、透明度或DPI。
- 界面显示当前识别引擎名称。`.preview_cache/ocr/last_run.json`记录最近一次实际模型、文件路径、结果及耗时，供核查。
- 启动脚本检查ONNX Runtime版本，依赖列表移除旧rapidocr_onnxruntime。本机已安装但未使用的旧库不影响新流程。

## 实际桌面验证

调用正式`CharacterExtractionWorker.start()`，通过Qt事件循环等待完成，读取002 TIF，不使用模型Mock。接收结果为一、切、衆，全部已确认；最近运行记录包含上述模型SHA-256与18708项字典，识别耗时约4.31秒（含该新进程模型加载）。

将这个真实结果送入`MainWindow.character_extraction_ready()`，验证单字列表数量为3、确认状态为已确认、引擎标签包含PP-OCRv6 Medium。使用Windows原生Qt平台渲染并核对预览布局。

自动测试46项通过，新增测试覆盖CTC重复和置信分数、扩展汉字、透明层与墨色不变、自动确认和默认导出、错误显式报告、模型校验失败及离线复用。

## 官方资料

1. [PaddleOCR官方识别模型与适用场景](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/module_usage/text_recognition.en.md)
2. [PP-OCRv6 Medium官方模型配置](https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml)
3. [RapidAI官方模型发布地址与SHA-256](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml)
4. [RapidOCR官方识别输入归一化实现](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/ch_ppocr_rec/main.py)
5. [PaddleOCR-VL-1.6官方古籍示例](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.6.en.md)

原始对比记录保存在本机`.preview_cache/ocr_research/comparison.json`，正式流程复测记录保存在`integrated_results.json`，目视参考保存在`reference_labels.json`。模型文件不纳入Git，其他机器通过程序后台下载相同哈希版本。
