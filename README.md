# Industrial Agentic AI

[![CI](https://github.com/SandipSuryawanshi-CSS-web/industrial-agentic-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SandipSuryawanshi-CSS-web/industrial-agentic-ai/actions/workflows/ci.yml)

Diagnoses plant alerts by combining fixed safety limits, an anomaly model and document search.
Runs offline by default. Azure OpenAI and Azure AI Search are optional.

**Status:** early demo that runs on a PC with simulated data. Work on Azure has not started. See the [roadmap](#roadmap).

**Why it matters:** a drifting flow meter can keep every tag inside its alarm limits. In the simulated tests below,
limits alone caught 2.4% of those readings. The anomaly model caught 99.95%.

**Built with:** Python, FastAPI, NumPy, Azure OpenAI, Azure AI Search, Terraform, Docker, GitHub Actions, Azure Pipelines

```mermaid
flowchart TD
    IN["Plant alert"] --> T["Telemetry agent"]
    T --> D["Document agent"]
    D --> S["Safety agent"]
    S --> L["Summary agent"]
    L --> OUT["Diagnosis"]
```

| Agent | What it does |
|---|---|
| Telemetry | Checks data quality, alarm limits and the anomaly model |
| Document | Finds procedures with local BM25 or Azure AI Search |
| Safety | Sets the status with fixed rules |
| Summary | Optionally explains the result with Azure OpenAI |

## Example
A dryer alert with high outlet temperature and low flow:

```powershell
python -m src.cli diagnose --query "Dryer outlet_temp spike" --temp 96.5 --flow 14 --pressure 2.6
```

Output, shortened:

```json
{
  "trace": [
    "TelemetryAgent: problems=0 breaches=2 anomaly=True age=not checked",
    "DocumentAgent: 2 documents (local-bm25)",
    "SafetyAgent: HOLD_FOR_OPERATOR_APPROVAL"
  ],
  "safety_status": "HOLD_FOR_OPERATOR_APPROVAL",
  "requires_human_approval": true,
  "recommended_actions": [
    "outlet_temp is 96.5 C: TRIP limit is 95 C.",
    "flow_rate is 14 m3/h: LOW limit is 18 m3/h.",
    "Verify the sensors against redundant transmitters before acting.",
    "[FDS-DRYER-01] Dryer outlet temperature normal range is 72-88 C. ...",
    "[SOP-CIP-04] Minimum CIP return flow is 18 m3/h. ..."
  ]
}
```

## Design decisions
- **The LLM never decides safety.** Fixed rules set the status before the LLM runs. Its text is dropped if it cites no document or an unknown one.
- **Missing data is never NORMAL.** Missing, misnamed or impossible readings return `INSUFFICIENT_DATA`. A limit breach still raises an alarm when other tags are missing.
- **Old data is never NORMAL.** Each tag has an age limit: 3 s for flow and pressure, 15 s for temperature, which changes
  slowly. A frozen value returns `INSUFFICIENT_DATA`. An old value beyond a limit still raises a hold, marked as not live.
- **The model finds what limits miss.** It learns how tags move together, using Mahalanobis distance.
- **Failures degrade safely.** If Azure AI Search fails, local documents are used. If the LLM fails, the diagnosis is returned without a summary.
- **No API keys.** Azure access uses Entra ID and a managed identity.

| Status | Meaning | Human approval |
|---|---|---|
| `NORMAL` | All tags present, within limits and consistent | No |
| `HOLD_FOR_OPERATOR_APPROVAL` | Limit breach, anomaly or emergency wording | Yes |
| `INSUFFICIENT_DATA` | Cannot judge with the data provided | Yes |

## Results on synthetic data
Share of faulty readings detected. The model's false alarm rate is 0.45%.

| Fault | Limits only | Model |
|---|---|---|
| Steam valve stuck | 100% | 100% |
| Strainer blocked | 97.8% | 100% |
| Overpressure | 99.5% | 100% |
| Flow meter drift (each tag within limits) | 2.4% | 99.95% |

Training and test data come from the same simulator, so these numbers do not predict performance on a real plant.

## Run it
Needs Python 3.14. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m src.cli diagnose --query "Dryer outlet_temp spike" --temp 96.5 --flow 14 --pressure 2.6
.\.venv\Scripts\python -m src.cli simulate --scenario flow_meter_drift
.\.venv\Scripts\python -m uvicorn src.api.main:app
```

The last command serves interactive API docs at http://localhost:8000/docs.

Other commands: `score`, `drift`, `train`, `eval`, `index`. Use `python -m src.cli <command> --help`.

## Project structure
| Path | Contents |
|---|---|
| `src/agents` | Telemetry, document, safety and summary agents, and the orchestrator |
| `src/ml` | Anomaly model, training and quality gate |
| `src/rag` | Local BM25 search and Azure AI Search |
| `src/llm` | Azure OpenAI summary with citation checks |
| `src/mlops` | Drift check and agent release gate |
| `src/api`, `src/cli.py` | REST API and command line |
| `src/telemetry` | Plant simulator and MQTT publisher |
| `data`, `models` | Sample documents, 18 evaluation cases and the trained model |
| `terraform` | Azure infrastructure |
| `tests` | Automated tests |

## Deploy to Azure
This creates paid resources. Copy `terraform/terraform.tfvars.example` to `terraform.tfvars` and fill it in first.

```powershell
az login
cd terraform
terraform init
terraform apply                          # 1. everything except the app
az acr build --registry (terraform output -raw acr_name) --image industrial-agentic-ai:v1 ..
terraform apply -var image_tag=v1        # 2. the app

$env:AZURE_OPENAI_ENDPOINT = terraform output -raw openai_endpoint
$env:AZURE_OPENAI_EMBEDDING_DEPLOYMENT = "embedding"
$env:AZURE_SEARCH_ENDPOINT = terraform output -raw search_endpoint
cd ..
.\.venv\Scripts\python -m src.cli index  # 3. upload the documents
```

Keep passing `image_tag` on later applies, or Terraform will remove the app. Remove everything with `terraform destroy`.

For CI/CD, create an Azure DevOps pipeline from `azure-pipelines.yml` and set the variables listed at the top of that file.
Its service connection needs permission to build in the registry and update the Container App.

## Roadmap
Planned work, in order. Nothing here has started yet.

- [ ] Set up the Azure account, budget alert and development VM
- [ ] Deploy to Azure, then automate it from GitHub
- [ ] Test document search with Azure AI Search and publish a score
- [ ] Add an operator approval step with a stored record
- [ ] Move the agents to LangGraph and add an MCP server
- [ ] Add model tracking and retraining
- [ ] Add login, a solution design document and a demo video

## Status and limits
- Not yet deployed to Azure. The Azure code is tested only with fakes, and the Azure pipeline has not been run.
- CI runs the tests, builds the Docker image, calls the running API and validates the Terraform code. It does not deploy.
- Documents, limits and telemetry are illustrative samples, not data from a real plant.
- Data age is checked only when the caller sends it (`age_seconds` in the API, `--age` in the CLI). The trace shows
  `age=not checked` otherwise. The age limits are demo values, and the MQTT publisher does not send timestamps yet.
- This is a decision-support demo, not a safety system. It never writes to a PLC or SCADA.
- The approval flag is returned to the caller; there is no approval screen or stored record yet.
- The API has no login. Terraform restricts it to one IP range.
- Emergency words are matched simply, so "no leak found" also raises a hold.
