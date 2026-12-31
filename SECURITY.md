# 安全与敏感信息

本项目提供推理服务入口和部署示例。实际环境的网络边界、身份管理、密钥存放、日志留存、模型来源及恢复演练需要由部署方配置和验证。

## 报告问题

若仓库的 Security 页面提供[私密漏洞报告入口](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/report-privately)，请使用该入口。若未开启，可通过通用 Issue 询问安全联系渠道。公开 Issue 中仅描述不含敏感信息的一般现象。不要粘贴可用凭据、真实对话、客户日志、内部主机信息或未经处理的追踪文件。

有助于复核的信息包括受影响的版本、组件、使用模式、最小的脱敏测试和预期行为。测试请使用自己有权操作的隔离环境。项目没有承诺固定响应时限。

## 部署前检查

- 仅向应用提供[模型列表与对话路径](docs/platform/api.md)。使用已有的受控 TLS 入口，阻止从业务入口访问管理接口、探针、Redis 和后端。按环境验证网络策略确实生效。[Kubernetes 与边缘路由](docs/platform/delivery.md)
- 分开设置租户、管理、指标、上游与存储凭据。配置只引用环境变量名。在集群中使用[受限访问的 Secret](https://kubernetes.io/docs/concepts/security/secrets-good-practices/)。按[租户双钥轮换](docs/platform/rotation.md)更新各进程。撤销旧密钥时逐入口复核。为巡检和按池维护[分别分配运维权限](docs/platform/api.md#给值班任务分配权限)，限制共享管理员密钥的使用。审计中的账号标识仅表明使用了哪份凭据。
- 限制配置目录、模型、分词器、运行记录和监控系统的访问范围。服务只转发工具调用。应用在执行有副作用的工具前，应独立鉴权和防止重复执行。
- 将共享域放在受控网络和专用存储中。启用严格加入、[持久化](https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/)和可验证的恢复流程。[共享存储丢失处理](docs/platform/quota.md)解释了为何不能默认把空库当作新集群。
- 故障注入、容量扫档和撤池会影响整个测试域。只在可独占的隔离环境执行。需要检查线上网关的一致性时，优先使用[只读核对](docs/platform/check.md)。

若发现密钥已经泄露，应先在对应系统撤销或替换密钥，再排查依赖它的服务、日志、制品和历史版本。[GitHub 的敏感信息处置指南](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)说明了历史副本和密钥撤销的处理方式。
