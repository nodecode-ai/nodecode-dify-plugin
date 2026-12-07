# Privacy Policy - Nodecode Dify Plugin

Last updated: 2026-12-07

This privacy policy explains how the **Nodecode** Dify Marketplace plugin (`nodecode/nodecode`, maintained by **Foresight Labs**) handles data when used inside Dify Cloud or Dify Community Edition.

## 1. What data the plugin transmits

The plugin itself does not collect, store, log, or sell any user data, telemetry, or analytics.

When you configure an API key and invoke a model in Dify, the plugin sends only the data required to fulfill your request directly over HTTPS to `https://api.nodecode.ai/v1`:

- **Credential validation (`GET /v1/models`):** your Nodecode API key in the `Authorization: Bearer` header to verify account access and available models.
- **Model inference (`POST /v1/chat/completions`):** the prompt messages, optional attached image inputs, tool schemas/results, model parameters, and optional `prompt_cache_key` supplied by your Dify workflow.

## 2. How data is handled by Nodecode (Memory-Only Zero Data Retention)

Nodecode is operated by **Foresight Labs** (Netherlands, European Union, GDPR compliant) under a strict **memory-only zero data retention (ZDR)** architecture:

- Prompts, images, tool payloads, and model completions are processed in volatile memory only.
- Prompts and completions are never logged to disk, stored in databases, shared with third-party data brokers, or used to train models.
- Error messages raised by this plugin omit prompt content, completion text, and API keys.

For full architectural and legal details, see:

- [Nodecode Zero Data Retention](https://nodecode.ai/zero-data-retention)
- [Nodecode Privacy Policy](https://nodecode.ai/privacy)

## 3. Third-party services

This plugin communicates exclusively with `https://api.nodecode.ai/v1`. It does not send requests to any analytics provider, proxy, or third-party service.

## 4. Contact

For privacy questions or security reports, contact `hi@nodecode.ai`.
