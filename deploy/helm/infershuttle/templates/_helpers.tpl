{{- define "infershuttle.selector" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name | quote }}
{{- end }}

{{- define "infershuttle.labels" -}}
{{ include "infershuttle.selector" . }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end }}

{{- define "infershuttle.image" -}}
{{- if .digest -}}
{{- printf "%s@%s" .repository .digest -}}
{{- else -}}
{{- printf "%s:%s" .repository .tag -}}
{{- end -}}
{{- end }}

{{- define "infershuttle.minimumReplicas" -}}
{{- ternary .Values.autoscaling.minReplicas .Values.replicaCount .Values.autoscaling.enabled -}}
{{- end }}

{{- define "infershuttle.validate" -}}
{{- if not (regexMatch "^[a-z][a-z0-9-]*$" .Release.Name) -}}
{{- fail "Use a DNS label starting with a letter for the release name" -}}
{{- end -}}
{{- if and .Values.autoscaling.enabled (gt .Values.autoscaling.minReplicas .Values.autoscaling.maxReplicas) -}}
{{- fail "autoscaling.minReplicas must not exceed maxReplicas" -}}
{{- end -}}
{{- if and .Values.topologySpread .Values.topologySpread.enabled -}}
{{- if not (semverCompare ">=1.30.0-0" .Capabilities.KubeVersion.Version) -}}
{{- fail "topologySpread.enabled requires Kubernetes 1.30 or newer" -}}
{{- end -}}
{{- if lt (int (include "infershuttle.minimumReplicas" .)) 2 -}}
{{- fail "topologySpread.enabled requires at least two replicas (replicaCount or autoscaling.minReplicas)" -}}
{{- end -}}
{{- end -}}
{{- if and .Values.networkPolicy.enabled (empty .Values.networkPolicy.allowedNamespaces) -}}
{{- fail "Set networkPolicy.allowedNamespaces before enabling ingress isolation" -}}
{{- end -}}
{{- $poolIDs := dict -}}
{{- $models := dict -}}
{{- if and (eq .Values.gateway.server.redis_registration "join") (not .Values.gateway.server.redis_url_env) -}}
{{- fail "Joining a domain requires redis_url_env" -}}
{{- end -}}
{{- if and .Values.gateway.server.shared_pools (not .Values.gateway.server.redis_url_env) -}}
{{- fail "shared_pools requires redis_url_env" -}}
{{- end -}}
{{- range .Values.gateway.pools -}}
{{- if and $.Values.gateway.server.shared_pools (not .version) -}}
{{- fail "shared_pools requires an explicit version for every pool" -}}
{{- end -}}
{{- if hasKey $poolIDs .id }}{{ fail "Duplicate pool ID" }}{{ end -}}
{{- $_ := set $poolIDs .id true -}}
{{- $_ := set $models .model true -}}
{{- end -}}
{{- $ids := dict -}}
{{- range .Values.gateway.models -}}
{{- if hasKey $ids .id }}{{ fail "Duplicate model ID" }}{{ end -}}
{{- $_ := set $ids .id true -}}
{{- if not (hasKey $models .id) }}{{ fail "Unknown model in gateway.models" }}{{ end -}}
{{- if and .tokenizer_file (not $.Values.tokenizerClaim) }}{{ fail "Set tokenizerClaim for tokenizer_file" }}{{ end -}}
{{- $output := int (default 4096 .max_output_tokens) -}}
{{- if or (gt (int (default 256 .default_output_tokens)) $output) (gt $output (int (default 32768 .max_model_len))) -}}
{{- fail "Require default_output_tokens <= max_output_tokens <= max_model_len" -}}
{{- end -}}
{{- end -}}
{{- $ids = dict -}}
{{- $keys := dict "INFER_ADMIN_KEY" true -}}
{{- with .Values.gateway.server.metrics_key_env -}}
{{- if hasKey $keys . }}{{ fail "Metrics and admin must use different keys" }}{{ end -}}
{{- $_ := set $keys . true -}}
{{- end -}}
{{- with .Values.gateway.server.redis_url_env -}}
{{- if hasKey $keys . }}{{ fail "Redis requires its own credential" }}{{ end -}}
{{- $_ := set $keys . true -}}
{{- end -}}
{{- range .Values.gateway.tenants -}}
{{- if hasKey $ids .id }}{{ fail "Duplicate tenant ID" }}{{ end -}}
{{- $_ := set $ids .id true -}}
{{- range $key := compact (list .key_env .secondary_key_env) -}}
{{- if hasKey $keys $key }}{{ fail "Every tenant credential must use a distinct key" }}{{ end -}}
{{- $_ := set $keys $key true -}}
{{- end -}}
{{- range .models -}}
{{- if not (hasKey $models .) }}{{ fail "Unknown model in tenant allowlist" }}{{ end -}}
{{- end -}}
{{- end -}}
{{- $ids = dict -}}
{{- range .Values.gateway.operators -}}
{{- if hasKey $ids .id }}{{ fail "Duplicate operator ID" }}{{ end -}}
{{- $_ := set $ids .id true -}}
{{- if hasKey $keys .key_env }}{{ fail "Every operator requires a distinct credential" }}{{ end -}}
{{- $_ := set $keys .key_env true -}}
{{- range .pools -}}
{{- if not (hasKey $poolIDs .) }}{{ fail "Unknown pool in operator allowlist" }}{{ end -}}
{{- end -}}
{{- end -}}
{{- range .Values.gateway.pools -}}
{{- if and .api_key_env (hasKey $keys .api_key_env) }}{{ fail "Never forward gateway credentials to a pool" }}{{ end -}}
{{- end -}}
{{- end }}

{{/* Deterministic TOML. The JSON Schema limits keys and value types. */}}
{{- define "infershuttle.config" -}}
{{- include "infershuttle.validate" . -}}
[server]
host = "0.0.0.0"
port = 14000
admin_key_env = "INFER_ADMIN_KEY"
{{- range $key, $value := .Values.gateway.server }}
{{ $key }} = {{ $value | mustToJson }}
{{- end }}
{{- range $table := list "tenants" "operators" "models" "pools" }}
{{- range index $.Values.gateway $table }}

[[{{ $table }}]]
{{- range $key, $value := . }}
{{ $key }} = {{ $value | mustToJson }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}

{{/* Import only referenced keys. Do not expose unrelated Secret entries via envFrom. */}}
{{- define "infershuttle.env" -}}
{{- $keys := list "INFER_ADMIN_KEY" -}}
{{- with .Values.gateway.server.metrics_key_env }}{{ $keys = append $keys . }}{{ end -}}
{{- with .Values.gateway.server.redis_url_env }}{{ $keys = append $keys . }}{{ end -}}
{{- range .Values.gateway.tenants -}}
{{- $keys = concat $keys (compact (list .key_env .secondary_key_env)) -}}
{{- end -}}
{{- range .Values.gateway.operators }}{{ $keys = append $keys .key_env }}{{ end -}}
{{- range .Values.gateway.pools -}}
{{- with .api_key_env }}{{ $keys = append $keys . }}{{ end -}}
{{- end -}}
{{- range $key := $keys | uniq | sortAlpha }}
- name: {{ $key | quote }}
  valueFrom:
    secretKeyRef:
      name: {{ $.Values.existingSecret | quote }}
      key: {{ $key | quote }}
{{- end }}
{{- end }}
