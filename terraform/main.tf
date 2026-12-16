terraform {
  required_version = ">= 1.6.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "azurerm" {
  features {}
  subscription_id = var.subscription_id
}

data "azurerm_client_config" "current" {}

resource "random_string" "suffix" {
  length  = 6
  upper   = false
  special = false
}

locals {
  name = "${var.prefix}-${random_string.suffix.result}"
}

resource "azurerm_resource_group" "rg" {
  name     = "${var.prefix}-rg"
  location = var.location
}

# ---------- AI services (Entra ID only, no API keys) ----------

resource "azurerm_cognitive_account" "openai" {
  name                  = "${local.name}-openai"
  resource_group_name   = azurerm_resource_group.rg.name
  location              = azurerm_resource_group.rg.location
  kind                  = "OpenAI"
  sku_name              = "S0"
  custom_subdomain_name = "${local.name}-openai"
  local_auth_enabled    = false
}

resource "azurerm_cognitive_deployment" "chat" {
  name                 = "chat"
  cognitive_account_id = azurerm_cognitive_account.openai.id

  model {
    format  = "OpenAI"
    name    = var.chat_model.name
    version = var.chat_model.version
  }

  sku {
    name     = var.chat_model.sku
    capacity = var.chat_model.capacity
  }
}

resource "azurerm_cognitive_deployment" "embedding" {
  name                 = "embedding"
  cognitive_account_id = azurerm_cognitive_account.openai.id

  model {
    format  = "OpenAI"
    name    = var.embedding_model.name
    version = var.embedding_model.version
  }

  sku {
    name     = var.embedding_model.sku
    capacity = var.embedding_model.capacity
  }

  depends_on = [azurerm_cognitive_deployment.chat]
}

resource "azurerm_search_service" "search" {
  name                         = "${local.name}-search"
  resource_group_name          = azurerm_resource_group.rg.name
  location                     = azurerm_resource_group.rg.location
  sku                          = var.search_sku
  local_authentication_enabled = false
}

# ---------- Permissions ----------

resource "azurerm_user_assigned_identity" "app" {
  name                = "${local.name}-app"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
}

resource "azurerm_role_assignment" "app" {
  for_each = {
    "AcrPull"                        = azurerm_container_registry.acr.id
    "Cognitive Services OpenAI User" = azurerm_cognitive_account.openai.id
    "Search Index Data Reader"       = azurerm_search_service.search.id
  }
  role_definition_name = each.key
  scope                = each.value
  principal_id         = azurerm_user_assigned_identity.app.principal_id
  principal_type       = "ServicePrincipal"
}

# Lets the person running Terraform build the search index.
resource "azurerm_role_assignment" "deployer" {
  for_each = {
    "Cognitive Services OpenAI User" = azurerm_cognitive_account.openai.id
    "Search Service Contributor"     = azurerm_search_service.search.id
    "Search Index Data Contributor"  = azurerm_search_service.search.id
  }
  role_definition_name = each.key
  scope                = each.value
  principal_id         = data.azurerm_client_config.current.object_id
}

# ---------- Application ----------

resource "azurerm_container_registry" "acr" {
  name                = replace("${local.name}acr", "-", "")
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "Basic"
  admin_enabled       = false
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${local.name}-logs"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "PerGB2018"
  retention_in_days   = 30
}

resource "azurerm_container_app_environment" "env" {
  name                       = "${local.name}-env"
  resource_group_name        = azurerm_resource_group.rg.name
  location                   = azurerm_resource_group.rg.location
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
}

# Created on the second apply, once an image exists in the registry.
resource "azurerm_container_app" "api" {
  count                        = var.image_tag == "" ? 0 : 1
  name                         = "${var.prefix}-api"
  resource_group_name          = azurerm_resource_group.rg.name
  container_app_environment_id = azurerm_container_app_environment.env.id
  revision_mode                = "Single"

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.app.id]
  }

  registry {
    server   = azurerm_container_registry.acr.login_server
    identity = azurerm_user_assigned_identity.app.id
  }

  ingress {
    external_enabled = true
    target_port      = 8000

    # The API has no login, so only your own address may call it.
    ip_security_restriction {
      name             = "owner"
      action           = "Allow"
      ip_address_range = var.allowed_ip_range
    }

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0
    max_replicas = 2

    container {
      name   = "api"
      image  = "${azurerm_container_registry.acr.login_server}/industrial-agentic-ai:${var.image_tag}"
      cpu    = 0.5
      memory = "1Gi"

      dynamic "env" {
        for_each = {
          AZURE_CLIENT_ID                   = azurerm_user_assigned_identity.app.client_id
          AZURE_OPENAI_ENDPOINT             = azurerm_cognitive_account.openai.endpoint
          AZURE_OPENAI_CHAT_DEPLOYMENT      = azurerm_cognitive_deployment.chat.name
          AZURE_OPENAI_EMBEDDING_DEPLOYMENT = azurerm_cognitive_deployment.embedding.name
          AZURE_SEARCH_ENDPOINT             = "https://${azurerm_search_service.search.name}.search.windows.net"
        }
        content {
          name  = env.key
          value = env.value
        }
      }

      liveness_probe {
        transport = "HTTP"
        port      = 8000
        path      = "/health"
      }
    }
  }

  # The pipeline updates the image after the first deployment.
  lifecycle {
    ignore_changes = [template[0].container[0].image]
  }

  depends_on = [azurerm_role_assignment.app]
}
