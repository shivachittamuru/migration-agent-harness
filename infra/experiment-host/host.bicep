targetScope = 'resourceGroup'

param location string = resourceGroup().location
param vmName string = 'migration-host'
@description('Reuse an existing VM without changing its immutable boot configuration.')
param reuseVm bool = false
param vmSize string = 'Standard_D4as_v7'
param adminUsername string = 'azureuser'
param sshPublicKey string
param sshSourceCidr string = ''
param foundryAccountName string
param modelName string = 'gpt-5.4'
@minLength(1)
param harnessOverlayBase64 string

var tags = {
  purpose: 'migration-harness'
  environment: 'experiment'
}
var inferenceRoleId = subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd')
var userCloudInit = replace(loadTextContent('cloud-init.yaml'), '__ADMIN_USER__', adminUsername)
var accountCloudInit = replace(userCloudInit, '__FOUNDRY_ACCOUNT__', foundryAccountName)
var modelCloudInit = replace(accountCloudInit, '__MODEL_NAME__', modelName)
var vmResourceId = resourceId('Microsoft.Compute/virtualMachines', vmName)

resource nsg 'Microsoft.Network/networkSecurityGroups@2024-05-01' = {
  name: '${vmName}-nsg'
  location: location
  tags: tags
  properties: {
    securityRules: empty(sshSourceCidr) ? [] : [
      {
        name: 'SSH-from-workstation'
        properties: {
          priority: 1000
          direction: 'Inbound'
          access: 'Allow'
          protocol: 'Tcp'
          sourcePortRange: '*'
          destinationPortRange: '22'
          sourceAddressPrefix: sshSourceCidr
          destinationAddressPrefix: '*'
        }
      }
    ]
  }
}

resource vnet 'Microsoft.Network/virtualNetworks@2024-05-01' = {
  name: '${vmName}-vnet'
  location: location
  tags: tags
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.42.0.0/16'
      ]
    }
    subnets: [
      {
        name: 'experiment'
        properties: {
          addressPrefix: '10.42.0.0/24'
          defaultOutboundAccess: false
          networkSecurityGroup: {
            id: nsg.id
          }
        }
      }
    ]
  }
}

resource publicIp 'Microsoft.Network/publicIPAddresses@2024-05-01' = {
  name: '${vmName}-ip'
  location: location
  tags: tags
  sku: {
    name: 'Standard'
  }
  properties: {
    publicIPAllocationMethod: 'Static'
  }
}

resource nic 'Microsoft.Network/networkInterfaces@2024-05-01' = {
  name: '${vmName}-nic'
  location: location
  tags: tags
  properties: {
    ipConfigurations: [
      {
        name: 'primary'
        properties: {
          privateIPAllocationMethod: 'Dynamic'
          subnet: {
            id: vnet.properties.subnets[0].id
          }
          publicIPAddress: {
            id: publicIp.id
          }
        }
      }
    ]
  }
}

resource reusedVm 'Microsoft.Compute/virtualMachines@2024-11-01' existing = if (reuseVm) {
  name: vmName
}

resource vm 'Microsoft.Compute/virtualMachines@2024-11-01' = if (!reuseVm) {
  name: vmName
  location: location
  tags: tags
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    hardwareProfile: {
      vmSize: vmSize
    }
    storageProfile: {
      imageReference: {
        publisher: 'Canonical'
        offer: 'ubuntu-24_04-lts'
        sku: 'server'
        version: '24.04.202612110'
      }
      osDisk: {
        name: '${vmName}-os'
        createOption: 'FromImage'
        diskSizeGB: 128
        deleteOption: 'Delete'
        managedDisk: {
          storageAccountType: 'StandardSSD_LRS'
        }
      }
    }
    osProfile: {
      computerName: vmName
      adminUsername: adminUsername
      customData: base64(replace(modelCloudInit, '__HARNESS_OVERLAY__', harnessOverlayBase64))
      linuxConfiguration: {
        disablePasswordAuthentication: true
        provisionVMAgent: true
        ssh: {
          publicKeys: [
            {
              path: '/home/${adminUsername}/.ssh/authorized_keys'
              keyData: sshPublicKey
            }
          ]
        }
      }
    }
    networkProfile: {
      networkInterfaces: [
        {
          id: nic.id
          properties: {
            primary: true
            deleteOption: 'Delete'
          }
        }
      ]
    }
    securityProfile: {
      securityType: 'TrustedLaunch'
      uefiSettings: {
        secureBootEnabled: true
        vTpmEnabled: true
      }
    }
    diagnosticsProfile: {
      bootDiagnostics: {
        enabled: true
      }
    }
  }
}

resource foundry 'Microsoft.CognitiveServices/accounts@2025-10-01-preview' existing = {
  name: foundryAccountName
}

resource hostInferenceRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(foundry.id, vmResourceId, inferenceRoleId)
  scope: foundry
  properties: {
    roleDefinitionId: inferenceRoleId
    principalId: reuseVm ? reusedVm!.identity.principalId : vm!.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource shutdown 'Microsoft.DevTestLab/schedules@2018-09-15' = {
  name: 'shutdown-computevm-${vmName}'
  location: location
  tags: tags
  properties: {
    status: 'Enabled'
    taskType: 'ComputeVmShutdownTask'
    dailyRecurrence: {
      time: '0100'
    }
    timeZoneId: 'UTC'
    targetResourceId: vmResourceId
    notificationSettings: {
      status: 'Disabled'
    }
  }
  dependsOn: [
    vm
  ]
}

output vmName string = vmName
output publicIpAddress string = publicIp.properties.ipAddress
output managedIdentityPrincipalId string = reuseVm ? reusedVm!.identity.principalId : vm!.identity.principalId
output sshEnabled bool = !empty(sshSourceCidr)
