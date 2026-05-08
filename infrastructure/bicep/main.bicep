/**
 * AzureRAG Infrastructure Deployment
 * Cheapest viable RAG on Azure using:
 * - Azure Container Apps (backend)
 * - Azure Static Web Apps (frontend)
 * - Azure Blob Storage
 * - Azure OpenAI Service
 */

param location string = resourceGroup().location
param projectName string = 'azurerag'
param containerAppName string = '${projectName}-api'
param staticWebAppName string = '${projectName}-web'
param storageAccountName string = uniqueString(resourceGroup().id, projectName)

@secure()
param openAIEndpoint string

@secure()
param openAIApiKey string

@secure()
param storageConnectionString string

// Azure Container Apps Environment
resource containerAppsEnv 'Microsoft.App/managedEnvironments@2023-05-01' = {
  name: '${projectName}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: ''
      }
    }
  }
}

// Container App for Backend API
resource containerApp 'Microsoft.App/containerApps@2023-05-01' = {
  name: containerAppName
  location: location
  properties: {
    managedEnvironmentId: containerAppsEnv.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        allowInsecure: false
      }
      secrets: [
        {
          name: 'openai-endpoint'
          value: openAIEndpoint
        }
        {
          name: 'openai-api-key'
          value: openAIApiKey
        }
        {
          name: 'storage-connection-string'
          value: storageConnectionString
        }
      ]
      env: [
        {
          name: 'AZURE_OPENAI_ENDPOINT'
          secretRef: 'openai-endpoint'
        }
        {
          name: 'AZURE_OPENAI_API_KEY'
          secretRef: 'openai-api-key'
        }
        {
          name: 'AZURE_STORAGE_CONNECTION_STRING'
          secretRef: 'storage-connection-string'
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: '${projectName}-api:latest' // Replace with your container registry
          resources: {
            cpu: json('0.5')
            memory: '1.0Gi'
          }
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 3
        rules: [
          {
            name: 'http-rule'
            http: {
              metadata: {
                concurrentRequests: '10'
              }
            }
          }
        ]
      }
    }
  }
}

// Storage Account
resource storageAccount 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: storageAccountName
  location: location
  sku: {
    name: 'Standard_LRS' // Cheapest option
  }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    supportsHttpsTrafficOnly: true
  }
}

// Blob Containers
resource documentsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storageAccount.name}/default/documents'
  properties: {
    publicAccess: 'None'
  }
}

resource embeddingsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  name: '${storageAccount.name}/default/embeddings'
  properties: {
    publicAccess: 'None'
  }
}

// Outputs
output apiEndpoint string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output storageAccountName string = storageAccount.name
