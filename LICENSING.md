# Licensing scope / 许可范围

The AGPL-3.0 licensing obligation in this repository targets the
`rule-intelligence` / `devin_r7` rule-engine code (under `engine/ruleintel/`)
and the downstream modifications or integration code that are combined with it
(`perception/`, `normalize/`, `transport/`, `demo/`). Commercial closed-source
use of that rule-engine scope requires a separate commercial license; please
leave a message in the upstream issue tracker:
`https://github.com/highhandli/rule-intelligence/issues`.

本仓库中的 AGPL-3.0 许可约束针对的是 `rule-intelligence` / `devin_r7`
规则引擎代码（`engine/ruleintel/`），以及与其结合的下游修改和集成代码
（`perception/`、`normalize/`、`transport/`、`demo/`）。该规则引擎范围如需
商业化闭源使用，请在上游 Issue 中留言协商单独商业授权。

External vision/runtime components are **not** relicensed by this repository:
Florence-2 (Microsoft, MIT license), PyTorch, transformers, Pillow, and any
model weights retain their own upstream licenses. This repository does not
redistribute model weights; it only contains download/launch scripts,
configuration and integration glue.

外部视觉/运行时组件不适用本仓库 AGPL-3.0 授权：Florence-2（微软，MIT 许可证）、
PyTorch、transformers、Pillow 以及任何模型权重都保留其各自上游许可证。
本仓库不分发模型权重，只包含下载/启动脚本、配置和集成胶水代码。

Demo images under `demo/images/`: `01`–`04` are stock material used for
pipeline verification; `05`–`07` are original photographs by the repository
author, contributed under the same AGPL-3.0 scope as documentation material.

`demo/images/` 下的示例图：`01`–`04` 为管线验证用素材图；
`05`–`07` 为仓库作者原创照片，以同样 AGPL-3.0 范围作为文档素材贡献。
