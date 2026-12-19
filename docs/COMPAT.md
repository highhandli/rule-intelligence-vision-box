# COMPAT.md — 引擎副本同步纪律

## 来源

`engine/ruleintel/` 复制自 `E:\dsl_llm_devin_swe2.1_high_r7\src\ruleintel`（devin_r7 冻结施工版）。

- 复制时点：2026-12-18
- 源目录无 git 历史（工作区拷贝），以内容清单哈希锚定：
  - engine manifest sha256（44 个 .py 文件逐层哈希的哈希）：
    `d94cbf5442455acf262870296be81c9e6c16fd9b6be950f14871535de2d1b900`
- 验证方式：在 `engine/ruleintel` 下执行
  `find . -type f -name "*.py" | sort | xargs sha256sum | sha256sum`（Linux/Git Bash）
  输出第一列应等于上述哈希。

## 双向流动规则

1. 引擎通用修复/升级 → 只在主仓库（rule-intelligence upstream）开发，**单向流入**本仓库。
2. 本仓库专有代码（perception/normalize/transport/demo）→ 不回流。
3. 引擎本地补丁：**原则上禁止**。确有必要时在下方登记，每条补丁必须注明原因与上游化计划。

## 同步策略（用户既定纪律）

下游项目钉住 major 版本：r7 冻结版使用至上游发布下一个大版本（r8+）并经主动决策后同步。
不追小版本漂移。每次同步后重算上表 manifest 哈希并更新本文件。

## 本地补丁登记

（当前为空）

## 上游对应关系验证（2026-12-19）

与上游仓库 `highhandli/rule-intelligence` 基准提交
`debd07616ce20d37629a96641b388b72a235b4a1`（2026-12-18）的
`implementations/devin_r7/src/ruleintel` 对比：

- 44 个 .py 文件，文件集完全一致
- 其中 41 个文件逐字节相同；3 个文件（`hypothesis_induction.py` /
  `premise_gate.py` / `premise_truth.py`）仅行尾符不同——上游为 CRLF，
  本仓库已归一化为 LF（`.gitattributes` 强制），剥离 `\r` 后逐字节相同
- 结论：**引擎内容与上游 debd076 等价，零本地补丁**。
  manifest 哈希差异全部由行尾符归一化造成，审计时以剥离 `\r` 后的内容为准

