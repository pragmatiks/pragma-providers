## gcp-v7.3.19 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.1.0 (#230)

## gcp-v7.3.18 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.0.1 (#229)

### Refactor

- **gcp**: drop habitual leading underscores (PRA-1061)

## gcp-v7.3.17 (2026-11-29)

### Fix

- **deps**: update pragmatiks-sdk to v35.0.0

## gcp-v7.3.16 (2026-11-28)

### Fix

- **gcp**: require pragmatiks-sdk 34 for the protocol 10 host (PRA-502)

## gcp-v7.3.15 (2026-11-24)

### Fix

- **deps**: update pragmatiks-sdk to v33.0.1 (#222)

## gcp-v7.3.14 (2026-11-23)

### Fix

- **gcp**: require pragmatiks-sdk 33 for the protocol 9 host

## gcp-v7.3.13 (2026-11-20)

### Fix

- **gcp**: require pragmatiks-sdk 31 for the protocol 8 host (PRA-479)

## gcp-v7.3.12 (2026-11-20)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.2 (#212)

## gcp-v7.3.11 (2026-11-20)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.1 (#211)

## gcp-v7.3.10 (2026-11-18)

### Fix

- **deps**: update pragmatiks-sdk to v30.1.0 (#209)

## gcp-v7.3.9 (2026-11-17)

### Fix

- **deps**: update pragmatiks-sdk to v30.0.0

## gcp-v7.3.8 (2026-11-12)

### Refactor

- **gcp**: report vitals instead of health (PRA-855)

## gcp-v7.3.7 (2026-11-12)

### Fix

- **deps**: update pragmatiks-sdk to v27.7.0 (#199)

## gcp-v7.3.6 (2026-11-12)

### Refactor

- **gcp**: read resolved config through Resource.resolved (PRA-917)

## gcp-v7.3.5 (2026-11-12)

### Fix

- **deps**: update pragmatiks-sdk to v27.6.0 (#197)

## gcp-v7.3.4 (2026-11-09)

### Fix

- **deps**: update pragmatiks-sdk to v27.0.1

## gcp-v7.3.3 (2026-11-07)

### Fix

- **deps**: update pragmatiks-sdk to v26.0.1 (#168)

## gcp-v7.3.2 (2026-11-07)

### Fix

- **deps**: update pragmatiks-sdk to v25.2.0 (#167)

## gcp-v7.3.1 (2026-11-07)

### Fix

- **gcp**: skip GKE update waits when the release channel already matches

## gcp-v7.3.0 (2026-11-06)

### Feat

- **gcp**: refuse at observe a secret, cluster or instance this resource did not create (PRA-598)

### Fix

- **gcp**: state only what the recognized-conflict log does (PRA-598)
- **gcp**: recognize create conflicts and observes through one marker check (PRA-598)
- **deps**: update pragmatiks-sdk to v25.1.0 (#158)
- **deps**: update pragmatiks-sdk to v25.0.0 (#156)

## gcp-v7.2.15 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v24.1.0 (#155)

## gcp-v7.2.14 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v24.0.0 (#154)
- **deps**: update pragmatiks-sdk to v23.1.0 (#153)

## gcp-v7.2.13 (2026-11-05)

### Fix

- **deps**: update pragmatiks-sdk to v23.0.0 (#152)

## gcp-v7.2.12 (2026-11-02)

### Fix

- **gcp**: recognize a resource's own object on a create conflict

## gcp-v7.2.11 (2026-11-02)

### Fix

- **gcp**: refuse an existing object on create instead of adopting it

## gcp-v7.2.10 (2026-11-02)

### Fix

- **deps**: update pragmatiks-sdk to v22.0.1 (#133)

## gcp-v7.2.9 (2026-11-01)

### Fix

- **deps**: update pragmatiks-sdk to v21.0.0 (#132)

## gcp-v7.2.8 (2026-10-30)

### Fix

- **deps**: update pragmatiks-sdk to v20.0.0 (#131)

## gcp-v7.2.7 (2026-10-29)

### Fix

- **gcp**: send the Cloud SQL user password on every update (PRA-815)
- **deps**: update pragmatiks-sdk to v19.0.0 (#127)

## gcp-v7.2.6 (2026-10-23)

## gcp-v7.2.5 (2026-10-18)

### Fix

- **deps**: update pragmatiks-sdk to v18.0.0 (#118)

## gcp-v7.2.4 (2026-10-16)

### Fix

- **scripts**: publish through pragma CLI 12 and read the catalog before building

## gcp-v7.2.3 (2026-10-15)

### Fix

- **deps**: update pragmatiks-sdk to v17.0.0 (#115)

## gcp-v7.2.2 (2026-10-09)

### Fix

- **scripts**: drive platform publish from pragma exit codes (#114)

## gcp-v7.2.1 (2026-10-07)

### Fix

- **pragma**: publish as pragmatiks-pragma
- **github**: publish as pragmatiks-github
- **vercel**: publish as pragmatiks-vercel
- **supabase**: publish as pragmatiks-supabase
- **agno**: publish as pragmatiks-agno
- **qdrant**: publish as pragmatiks-qdrant
- **kubernetes**: publish as pragmatiks-kubernetes
- **gcp**: publish as pragmatiks-gcp

## gcp-v7.2.0 (2026-10-07)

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

## gcp-v7.1.1 (2026-10-06)

### Fix

- **deps**: update pragmatiks-sdk to v16.0.0 (#111)

## gcp-v7.1.0 (2026-10-02)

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

## gcp-v7.0.0 (2026-10-01)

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

### Fix

- **deps**: update pragmatiks-sdk to v14.0.0 (#107)


- drop provider test suites, pin ruff/ty/uv, template observe-then-act on SDK 14

## gcp-v6.0.9 (2026-09-01)

### Fix

- **deps**: update pragmatiks-sdk to v13.0.0 (#105)

## gcp-v6.0.8 (2026-08-28)

### Fix

- **deps**: update pragmatiks-sdk to v12.0.0 (#104)

## gcp-v6.0.7 (2026-07-24)

### Fix

- **deps**: update pragmatiks-sdk to v11.0.0 (#103)

## gcp-v6.0.6 (2026-07-23)

### Fix

- **deps**: update pragmatiks-sdk to v10.0.0 (#102)

## gcp-v6.0.5 (2026-07-22)

### Fix

- **ci**: run pragma publish on shared changes

## gcp-v6.0.4 (2026-07-22)

### Fix

- **ci**: publish providers through the unified publish route
- **deps**: update pragmatiks-sdk to v9.0.1 (#101)

## gcp-v6.0.3 (2026-07-22)

### Fix

- **ci**: republish providers on automated sdk updates

## gcp-v6.0.2 (2026-07-22)

### Fix

- require pragmatiks-sdk >= 8.0.0 across providers

## gcp-v6.0.1 (2026-05-09)

### Fix

- **publish**: push tags reliably so cz finds previous version (#96)

## gcp-v6.0.0 (2026-05-09)

### Feat

- **publish**: add register_only dispatch mode (#94)

## gcp-v5.0.2 (2026-05-09)

## gcp-v5.0.1 (2026-05-09)

### Fix

- **publish**: pin --allow-no-commit dispatches to PATCH increment (#92)
- **publish**: hoist provider lookup out of f-string (#91)
- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)
- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v5.0.0 (2026-05-08)

### Fix

- **publish**: hoist provider lookup out of f-string (#91)
- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)
- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v4.0.0 (2026-05-08)

### Fix

- **publish**: post directly to Console wheel-register endpoint (#90)
- **publish**: mint JWT M2M tokens instead of opaque (#88)
- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v3.0.0 (2026-05-08)

### Fix

- **publish**: mint JWT M2M tokens instead of opaque (#88)
- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v2.0.0 (2026-05-08)

### Fix

- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v1.0.1 (2026-05-08)

### Fix

- **publish-script**: pin provider wheel via PEP 508 direct reference (#87)

## gcp-v1.0.0 (2026-05-08)

### Feat

- register PyPI wheel via pragma CLI, switch PyPI auth to OIDC (PRA-382) (#82)
- **agno**: add thinking-mode support to models/anthropic (#78)
- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.187.0 (2026-05-07)

### Feat

- **agno**: add thinking-mode support to models/anthropic (#78)
- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.186.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.185.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.184.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: detect new commitizen no-commits output (#77)
- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.183.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.182.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.181.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.180.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.179.0 (2026-04-25)

### Feat

- **ci**: add allow_no_commit dispatch input for catalog repopulation (PRA-369) (#76)
- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.178.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: forward provider metadata from pyproject to /console publish (PRA-369) (#75)
- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.177.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.176.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **ci**: mint opaque M2M token (mt_*) instead of JWT-format (PRA-369) (#74)
- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.175.0 (2026-04-25)

### Feat

- **ci**: migrate provider publish to ConsoleMachine + /console publish endpoint (PRA-369) (#73)
- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.174.0 (2026-04-23)

### Feat

- rename canonical platform providers from pragmatiks/* to platform/* (PRA-368) (#72)
- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- **agno**: remove workflows placeholder field to satisfy sdk type validation (#71)
- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.173.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.172.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.171.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.170.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.169.0 (2026-04-21)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.168.0 (2026-04-20)

### Feat

- **agno**: honest readiness for runner + credential validation (#69)

### Fix

- refresh provider lockfiles to resolve cross-provider deps (#70)
- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.1 (2026-04-20)

### Fix

- **pragma**: correct FieldReference syntax in README (#68)

## gcp-v0.167.0 (2026-04-18)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.166.0 (2026-04-16)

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

## gcp-v0.165.0 (2026-04-16)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.164.0 (2026-04-16)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.163.0 (2026-04-13)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.162.0 (2026-04-07)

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

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.161.0 (2026-04-04)

### Feat

- accept workflow_dispatch trigger for CLI cascade
- add icon_url to all provider pyproject.toml

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.160.0 (2026-04-03)

### Feat

- add icon_url to all provider pyproject.toml

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.159.0 (2026-04-03)

### Fix

- remove redundant PRAGMA_API_URL env var from publish workflow
- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.158.0 (2026-04-03)

### Fix

- use PRAGMA_AUTH_TOKEN secret instead of CLERK_SECRET_KEY for store publish
- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.157.0 (2026-04-03)

### Fix

- set PRAGMA_API_URL in publish workflow for pragma store
- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.156.0 (2026-04-03)

### Fix

- install pragma CLI and add git push retry to publish workflow
- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.155.1 (2026-04-03)

### Fix

- restructure publish workflow as per-provider DAG with API token auth

## gcp-v0.155.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- simplify publish workflow - remove change detection, isolate PyPI uploads
- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.154.0 (2026-04-03)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- add supabase, vercel, github to publish and CI workflows
- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.153.0 (2026-03-27)

### Feat

- add GitHub provider with Repository, Environment, and Secret resources (#59)
- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.152.0 (2026-03-27)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.151.0 (2026-03-27)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.150.0 (2026-03-25)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **ci**: update per-provider lockfiles in update-sdk workflow
- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.149.0 (2026-03-25)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **ci**: pull --rebase before push and fix update-sdk auto-merge
- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.148.0 (2026-03-25)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.147.0 (2026-03-25)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

### Refactor

- remove provider identity from Python classes (PRA-269)

## gcp-v0.146.0 (2026-03-19)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.145.0 (2026-03-19)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.144.0 (2026-03-17)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.143.0 (2026-03-16)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- use PyPI JSON API for version availability polling (#46)
- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.142.0 (2026-03-16)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- add PyPI availability polling to update-sdk workflow (#45)
- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.141.0 (2026-03-07)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- **gcp**: replace fake $ref syntax with actual reference format in docstrings (#42)
- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.134.0 (2026-02-27)

### Feat

- add pragma store publish to CI/CD pipeline (#35)
- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.140.0 (2026-03-06)

### Feat

- add explicit upgrade/downgrade methods to all resources (PRA-226) (#41)
- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.139.0 (2026-03-04)

### Feat

- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.138.0 (2026-03-04)

### Feat

- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.137.0 (2026-03-04)

### Feat

- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

### Fix

- remove editable SDK source overrides from provider pyproject.toml files (#38)

## gcp-v0.136.0 (2026-03-04)

### Feat

- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

## gcp-v0.135.0 (2026-03-01)

### Feat

- migrate provider configs to Field[T] and ImmutableField[T] (PRA-225) (#36)

## gcp-v0.134.0 (2026-02-25)

### Feat

- add kubernetes/namespace resource type (PRA-177) (#34)
- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.133.0 (2026-02-25)

### Feat

- add store metadata and seed script (PRA-211) (#33)
- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.132.0 (2026-02-24)

### Feat

- add store metadata fields to provider copier template (PRA-193) (#32)
- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.131.0 (2026-02-23)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.130.0 (2026-02-09)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle CloudSQL 400 error when deleting non-existent user
- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.129.0 (2026-02-09)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **agno**: remove wait_ready calls from runner resource application
- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.128.0 (2026-02-09)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **gcp**: handle HTTP 400 for already-existing CloudSQL databases
- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.127.0 (2026-02-07)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.126.0 (2026-02-07)

### Feat

- **agno**: add knowledge and content resource support (#30)
- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.125.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **agno**: drop --frozen from Dockerfile uv sync (incompatible with --no-sources)
- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.124.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

### Fix

- **ci**: prevent infinite publish loop on bump commits

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.123.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.122.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.121.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.120.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.119.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.118.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.117.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.116.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.115.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.114.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.113.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.112.0 (2026-02-07)

### Feat

- **agno**: add team resource, runner auth, model discriminators, and memory config (#29)

## gcp-v0.111.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.110.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.109.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.108.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.107.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.106.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.105.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.104.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.103.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.102.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.101.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.100.0 (2026-02-07)

### Feat

- **kubernetes**: add startup probe support and authorized_user credentials (#28)

## gcp-v0.99.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.98.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.97.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.96.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.95.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.94.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.93.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.92.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.91.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.90.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.89.0 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.1 (2026-02-05)

### Fix

- **agno**: runtime dependencies and import fix (#27)

## gcp-v0.88.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.87.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.86.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.85.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.84.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.83.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.82.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.81.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-02-02)

### Feat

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

### Fix

- **ci**: output builds to workspace dist directory
- **ci**: use env vars instead of dynamic expressions in publish workflow
- **gcp**: add defaults for optional outputs to ensure serialization
- **gcp**: use Dependency.resolve() for instance access (#16)

### Refactor

- **agno**: DRY refactor with base classes and spec pattern (#23)
- **agno**: use pytest-mock MockType instead of Any for mock typing
- **agno**: move mock_mcp_tools fixture to conftest.py

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.80.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.79.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.78.0 (2026-02-02)

### Feat

- **agno**: rebuild agent, add team and deployment resources (#24)

### Fix

- **agno**: rewrite agent tests for current AgentConfig implementation
- **gcp**: convert db_port to int in CloudSQL database outputs
- **ci**: use PyPI API for availability check instead of pip index

## gcp-v0.77.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.76.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.75.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.74.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.73.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.72.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.71.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.70.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.69.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.68.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.67.0 (2026-01-29)

### Feat

- **qdrant**: add LoadBalancer exposure and API key authentication (#11)

## gcp-v0.66.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.65.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.64.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.63.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.62.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.61.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.60.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.59.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.58.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.57.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.56.0 (2026-01-29)

### Feat

- **kubernetes**: add kubernetes provider with lightkube

## gcp-v0.55.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.54.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.53.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.52.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.51.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.50.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.49.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.48.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.47.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.46.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.45.0 (2026-01-29)

### Feat

- **gcp**: add logs() and health() methods to GKE resource

## gcp-v0.44.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.43.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.42.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.41.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.40.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.39.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.38.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.37.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.36.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.35.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.34.0 (2026-01-29)

### Feat

- **gcp**: rename region to location for zonal cluster support

## gcp-v0.33.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.32.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.31.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.30.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.29.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.28.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.27.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.26.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.25.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.24.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.23.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.22.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.21.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.20.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.19.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.18.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.17.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.16.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.15.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.14.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.13.0 (2026-01-29)

### Feat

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

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.12.0 (2026-01-28)

### Feat

- **agno**: add agent resource for deploying AI agents to GKE (#9)
- **qdrant**: add database resource that deploys to GKE via Helm (#8)
- **gcp**: add GKE Autopilot cluster resource (#7)
- **docling**: add docling provider for document parsing (#6)
- **qdrant**: add qdrant provider with collection resource (#5)
- **openai**: add embeddings resource for text embedding generation (#4)
- add provider template for pragma providers init (#3)
- **openai**: add openai provider with chat_completions resource
- **anthropic**: add anthropic provider with messages resource (#1)

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.11.0 (2026-01-25)

### Feat

- **agno**: add agent resource for deploying AI agents to GKE (#9)
- **qdrant**: add database resource that deploys to GKE via Helm (#8)
- **gcp**: add GKE Autopilot cluster resource (#7)
- **docling**: add docling provider for document parsing (#6)
- **qdrant**: add qdrant provider with collection resource (#5)
- **openai**: add embeddings resource for text embedding generation (#4)
- add provider template for pragma providers init (#3)
- **openai**: add openai provider with chat_completions resource
- **anthropic**: add anthropic provider with messages resource (#1)

### Fix

- **ci**: use GitHub App token for push to bypass branch protection

## gcp-v0.10.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.9.0 (2026-01-18)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.8.0 (2026-01-16)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.7.0 (2026-01-15)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.6.0 (2026-01-15)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.5.0 (2026-01-15)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.4.0 (2026-01-15)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.3.0 (2026-01-14)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.2.1 (2026-01-14)

### Fix

- **deps**: update pragmatiks-sdk to v0.6.0

## gcp-v0.2.0 (2026-01-14)

### Feat

- **gcp**: require credentials from pragma/secret for multi-tenant auth
- add PyPI publishing and rename to pragmatiks-gcp-provider
- **gcp**: add GCP provider with Secret Manager resource

### Fix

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

- **gcp**: use native async client for Secret Manager
