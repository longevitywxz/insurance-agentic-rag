# Security / 安全范围

This is a learning and development application. Bind the demo to loopback.
Set strong credentials before deployment. Keep provider keys server-side.
OpenAPI is exposed for local development; review public exposure before hosting.

Documents and model output are untrusted data. Account, version, source,
action and write permissions must be enforced by application code.
Prompt rules alone are not an authorization boundary.

Report vulnerabilities using GitHub private vulnerability reporting if enabled.
Otherwise open an issue without exploit details or credentials and request a private channel.
No response-time SLA or production security certification is claimed.
