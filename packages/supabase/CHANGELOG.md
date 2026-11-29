## supabase-v6.3.5 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.1.0 (#230)

## supabase-v6.3.4 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.0.1 (#229)

## supabase-v6.3.3 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.0.0

## supabase-v6.3.2 (2026-11-28)

### Fix

- **supabase**: require pragmatiks-sdk 34 for the protocol 10 host (PRA-502)

## supabase-v6.3.1 (2026-11-24)

### Fix

- **deps**: update pragmatiks-sdk to v33.0.1 (#222)

## supabase-v6.3.0 (2026-11-23)

### Feat

- **supabase**: hold the project access token and database password as SecretStr

## supabase-v6.2.27 (2026-11-20)

### Fix

- **supabase**: require pragmatiks-sdk 31 for the protocol 8 host (PRA-479)

## supabase-v6.2.26 (2026-11-20)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.2 (#212)

## supabase-v6.2.25 (2026-11-20)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.1 (#211)

## supabase-v6.2.24 (2026-11-18)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.0 (#209)

## supabase-v6.2.23 (2026-11-17)

### Fix

- **deps**: update pragmatiks-sdk to v30.0.0

## supabase-v6.2.22 (2026-11-12)

### Refactor

- **supabase**: report vitals instead of health (PRA-855)

## supabase-v6.2.21 (2026-11-12)

### Fix

- **deps**: update pragmatiks-sdk to v27.7.0 (#199)

## supabase-v6.2.20 (2026-11-12)

### Refactor

- **supabase**: read resolved config through Resource.resolved (PRA-917)

## supabase-v6.2.19 (2026-11-12)

### Fix

- **deps**: update pragmatiks-sdk to v27.6.0 (#197)

## supabase-v6.2.18 (2026-11-09)

### Fix

- **deps**: update pragmatiks-sdk to v27.0.1

## supabase-v6.2.17 (2026-11-07)

### Fix

- **deps**: update pragmatiks-sdk to v26.0.1 (#168)

## supabase-v6.2.16 (2026-11-07)

### Fix

- **deps**: update pragmatiks-sdk to v25.2.0 (#167)

## supabase-v6.2.15 (2026-11-06)

### Fix

- **deps**: update pragmatiks-sdk to v25.1.0 (#158)
- **deps**: update pragmatiks-sdk to v25.0.0 (#156)

## supabase-v6.2.14 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v24.1.0 (#155)

## supabase-v6.2.13 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v24.0.0 (#154)
- **deps**: update pragmatiks-sdk to v23.1.0 (#153)

## supabase-v6.2.12 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v23.0.0 (#152)

## supabase-v6.2.11 (2026-11-02)

### Fix

- **supabase**: wait until a project is observable after create, update and delete
- **deps**: update pragmatiks-sdk to v22.0.1 (#133)

## supabase-v6.2.10 (2026-11-01)

### Fix

- **deps**: update pragmatiks-sdk to v21.0.0 (#132)

## supabase-v6.2.9 (2026-10-30)

### Fix

- **deps**: update pragmatiks-sdk to v20.0.0 (#131)

## supabase-v6.2.8 (2026-10-29)

### Fix

- **supabase**: send the project database password on every update (PRA-836)

## supabase-v6.2.7 (2026-10-29)

### Fix

- **deps**: update pragmatiks-sdk to v19.0.0 (#127)

## supabase-v6.2.6 (2026-10-23)

## supabase-v6.2.5 (2026-10-18)

### Fix

- **deps**: update pragmatiks-sdk to v18.0.0 (#118)

## supabase-v6.2.4 (2026-10-16)

### Fix

- **scripts**: publish through pragma CLI 12 and read the catalog before building

## supabase-v6.2.3 (2026-10-15)

### Fix

- **deps**: update pragmatiks-sdk to v17.0.0 (#115)

## supabase-v6.2.2 (2026-10-09)

### Fix

- **scripts**: drive platform publish from pragma exit codes (#114)

## supabase-v6.2.1 (2026-10-07)

### Fix

- **pragma**: publish as pragmatiks-pragma
- **github**: publish as pragmatiks-github
- **vercel**: publish as pragmatiks-vercel
- **supabase**: publish as pragmatiks-supabase
- **agno**: publish as pragmatiks-agno
- **qdrant**: publish as pragmatiks-qdrant
- **kubernetes**: publish as pragmatiks-kubernetes
- **gcp**: publish as pragmatiks-gcp

## supabase-v6.2.0 (2026-10-07)

### Feat

- **template**: scaffold and publish providers for wheel admission
- **vercel**: carry the catalog description and keywords in the project metadata
- **supabase**: carry the catalog description and keywords in the project metadata
- **qdrant**: carry the catalog description and keywords in the project metadata
- **pragma**: carry the catalog description and keywords in the project metadata
- **kubernetes**: carry the catalog description and keywords in the project metadata
- **github**: carry the catalog description and keywords in the project metadata
- **gcp**: carry the catalog description and keywords in the project metadata
- **agno**: carry the catalog description and keywords in the project metadata

## supabase-v6.1.1 (2026-10-06)

### Fix

- **deps**: update pragmatiks-sdk to v16.0.0 (#111)

## supabase-v6.1.0 (2026-10-02)

### Feat

- **template**: declare the pragma.provider entry point in scaffolded providers
- **vercel**: declare the pragma.provider entry point
- **supabase**: declare the pragma.provider entry point
- **qdrant**: declare the pragma.provider entry point
- **pragma**: declare the pragma.provider entry point
- **kubernetes**: declare the pragma.provider entry point
- **github**: declare the pragma.provider entry point
- **gcp**: declare the pragma.provider entry point
- **agno**: declare the pragma.provider entry point

### Fix

- **deps**: update pragmatiks-sdk to v15.0.0 (#109)
- **qdrant,agno**: require kubernetes-provider 2.0.1 and gcp-provider 7 for observe-then-act
- **kubernetes**: require pragmatiks-gcp-provider 7 for observe-then-act

## supabase-v6.0.0 (2026-10-01)

### BREAKING CHANGE

- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- requires pragmatiks-sdk>=14.0.0.
- providers require pragmatiks-sdk>=14.0.0.

### Feat

- **vercel**: observe-then-act handlers on pragmatiks-sdk 14
- **supabase**: observe-then-act handlers on pragmatiks-sdk 14
- **pragma**: observe-then-act handlers on pragmatiks-sdk 14
- **github**: observe-then-act handlers on pragmatiks-sdk 14
- **agno**: observe-then-act handlers on pragmatiks-sdk 14
- **qdrant**: observe-then-act handlers on pragmatiks-sdk 14
- **kubernetes**: observe-then-act handlers on pragmatiks-sdk 14
- **gcp**: observe-then-act handlers on pragmatiks-sdk 14


- drop provider test suites, pin ruff/ty/uv, template observe-then-act on SDK 14

## supabase-v5.0.10 (2026-10-01)

### Fix

- **deps**: update pragmatiks-sdk to v14.0.0 (#107)

## supabase-v5.0.9 (2026-09-01)

### Fix

- **deps**: update pragmatiks-sdk to v13.0.0 (#105)

## supabase-v5.0.8 (2026-08-28)

### Fix

- **deps**: update pragmatiks-sdk to v12.0.0 (#104)

## supabase-v5.0.7 (2026-07-24)

### Fix

- **deps**: update pragmatiks-sdk to v11.0.0 (#103)

## supabase-v5.0.6 (2026-07-23)

### Fix

- **deps**: update pragmatiks-sdk to v10.0.0 (#102)

## supabase-v5.0.5 (2026-07-22)

### Fix

- **ci**: run pragma publish on shared changes

## supabase-v5.0.4 (2026-07-22)

### Fix

- **ci**: publish providers through the unified publish route
- **deps**: update pragmatiks-sdk to v9.0.1 (#101)

## supabase-v5.0.3 (2026-07-22)

### Fix

- **ci**: republish providers on automated sdk updates

## supabase-v5.0.2 (2026-07-22)

### Fix

- require pragmatiks-sdk >= 8.0.0 across providers

## supabase-v5.0.1 (2026-05-09)

### Fix

- **publish**: push tags reliably so cz finds previous version (#96)

## supabase-v5.0.0 (2026-05-09)

### Feat

- **publish**: add register_only dispatch mode (#94)

## supabase-v4.0.2 (2026-05-09)

## supabase-v4.0.1 (2026-05-09)

### Fix

- **publish**: pin --allow-no-commit dispatches to PATCH increment (#92)
- **publish**: hoist provider lookup out of f-string (#91)
- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)

## supabase-v4.0.0 (2026-05-08)

### Fix

- **publish**: hoist provider lookup out of f-string (#91)
- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)

## supabase-v3.0.0 (2026-05-08)

### Fix

- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)

## supabase-v2.0.0 (2026-05-08)

### Fix

- **publish**: mint JWT M2M tokens instead of opaque (#88)

## supabase-v1.0.1 (2026-05-08)

## supabase-v1.0.0 (2026-05-08)

### Feat

- register PyPI wheel via pragma CLI, switch PyPI auth to OIDC (PRA-382) (#82)
- **agno**: add thinking-mode support to models/anthropic (#78)
- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.38.0 (2026-05-07)

### Feat

- **agno**: add thinking-mode support to models/anthropic (#78)
- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.37.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.36.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.35.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.34.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.33.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.32.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.31.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.30.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.29.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.28.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.27.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.26.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.25.0 (2026-04-23)

### Feat

- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.24.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.23.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.22.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.21.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.20.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.19.0 (2026-04-20)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)
- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.18.0 (2026-04-20)

### Feat

- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **pragma**: correct FieldReference syntax in README (#68)
- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.17.0 (2026-04-18)

### Feat

- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.16.0 (2026-04-18)

### Feat

- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.15.0 (2026-04-18)

### Feat

- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.14.0 (2026-04-18)

### Feat

- **pragma**: publish pragma provider via standard pipeline (#66)
- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.13.0 (2026-04-16)

### Feat

- **agno**: multi-entity AgentOS support on runner (#65)
- **kubernetes**: config resource with multi-cluster auth modes (#64)
- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.12.0 (2026-04-16)

### Feat

- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.11.0 (2026-04-16)

### Feat

- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.10.0 (2026-04-13)

### Feat

- **agno**: add output_schema for structured agent responses
- **agno**: add HITL fields to ToolsMCP and approvals_table to DbPostgres
- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- **agno**: mark api_key fields as SensitiveField for API response redaction (#61)
- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.9.0 (2026-04-07)

### Feat

- **ci**: skip builds for unchanged providers
- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.8.0 (2026-04-04)

### Feat

- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.7.0 (2026-04-03)

### Feat

- add icon_url to all provider pyproject.toml

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.6.0 (2026-04-03)

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.5.0 (2026-04-03)

### Fix

- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.4.0 (2026-04-03)

### Fix

- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.3.0 (2026-04-03)

### Fix

- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.2.1 (2026-04-03)

### Fix

- restructure publish workflow as per-provider DAG with API token auth

## supabase-v0.2.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)
- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)
- **kubernetes**: add startup probe support and authorized_user credentials (#28)
- **agno**: rebuild agent, add team and deployment resources (#24)
- **kubernetes**: add Deployment resource (#25)
- **agno**: add memory/manager resource and abstract Model interface (#22)
- **agno**: implement knowledge/embedder/openai resource (#21)
- **agno**: add vectordb/qdrant resource for Qdrant vector store (#20)
- **agno**: add tools/mcp resource for MCP server integration
- **agno**: add tools/websearch resource wrapping DuckDuckGoTools (#19)
- **agno**: add prompt resource for reusable instruction templates (#18)
- **agno**: add db/postgres resource for agent storage (#17)
- **gcp**: add cloudsql resource for Cloud SQL instances (#14)
- **agno**: add models/openai resource (#13)
- **agno**: add models/anthropic resource (#12)
- **qdrant**: add LoadBalancer exposure and API key authentication (#11)
- **kubernetes**: add kubernetes provider with lightkube
- **gcp**: add logs() and health() methods to GKE resource
- **gcp**: rename region to location for zonal cluster support
- **gcp**: add standard cluster support to GKE resource
- **agno**: add agent resource for deploying AI agents to GKE (#9)
- **qdrant**: add database resource that deploys to GKE via Helm (#8)
- **gcp**: add GKE Autopilot cluster resource (#7)
- **docling**: add docling provider for document parsing (#6)
- **qdrant**: add qdrant provider with collection resource (#5)
- **openai**: add embeddings resource for text embedding generation (#4)
- add provider template for pragma providers init (#3)
- **openai**: add openai provider with chat_completions resource
- **anthropic**: add anthropic provider with messages resource (#1)
- **gcp**: improve module docstring with resource description
- **gcp**: require credentials from pragma/secret for multi-tenant auth
- add PyPI publishing and rename to pragmatiks-gcp-provider
- **gcp**: add GCP provider with Secret Manager resource

### Fix

- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)
- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits
- **agno**: runtime dependencies and import fix (#27)
- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index
- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)
- **ci**: use GitHub App token for push to bypass branch protection
- **deps**: update pragmatiks-sdk to v0.6.0
- **ci**: correct dist paths for workspace builds
- **ci**: collect built packages to central dist directory
- **gcp**: update README with actual Secret resource documentation
- **ci**: per-provider versioning with commitizen and change detection
- **deps**: update pragmatiks-sdk to v0.5.0
- **deps**: update pragmatiks-sdk to v0.4.0
- use default dist/ directory for PyPI publish
- **deps**: update pragmatiks-sdk to v0.3.1
- add pypi environment for trusted publisher
- add module-name for uv_build to find gcp_provider
- **deps**: update pragmatiks-sdk to v0.2.1
- **deps**: update pragmatiks-sdk to v0.1.3
- **ci**: pull before push to avoid race conditions
- format test file
- **deps**: update pragmatiks-sdk to v0.1.2
- **ci**: add ruff to dev dependencies

### Refactor

- remove provider identity from Python classes (PRA-269)
- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py
- **gcp**: use native async client for Secret Manager
