variable "subscription_id" {
  type = string
}

variable "location" {
  type    = string
  default = "centralindia"
}

variable "prefix" {
  type    = string
  default = "indai"
  validation {
    condition     = can(regex("^[a-z][a-z0-9]{2,9}$", var.prefix))
    error_message = "Use 3-10 lowercase letters or digits, starting with a letter."
  }
}

variable "allowed_ip_range" {
  description = "CIDR range allowed to call the API, for example 203.0.113.7/32."
  type        = string
  validation {
    condition     = can(cidrhost(var.allowed_ip_range, 0)) && !endswith(var.allowed_ip_range, "/0")
    error_message = "Use a CIDR range such as 203.0.113.7/32. The whole internet is not allowed."
  }
}

# No model defaults: availability depends on region and changes over time.
# List current models with: az cognitiveservices model list --location centralindia -o table
variable "chat_model" {
  type = object({
    name     = string
    version  = string
    sku      = optional(string, "GlobalStandard")
    capacity = optional(number, 10)
  })
}

variable "embedding_model" {
  type = object({
    name     = string
    version  = string
    sku      = optional(string, "GlobalStandard")
    capacity = optional(number, 10)
  })
}

variable "search_sku" {
  description = "Azure allows one free search service per subscription."
  type        = string
  default     = "free"
}

variable "image_tag" {
  description = "Leave empty on the first apply, then set it after pushing an image."
  type        = string
  default     = ""
}
