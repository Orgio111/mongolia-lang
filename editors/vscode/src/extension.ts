import * as vscode from 'vscode';
import { LanguageClient, ServerOptions, LanguageClientOptions } from 'vscode-languageclient/node';

let client: LanguageClient | undefined;

export function activate(context: vscode.ExtensionContext): void {
  const lspCommand = vscode.workspace.getConfiguration('mongolia').get<string>('lspPath', 'mn-lsp');
  const dapCommand = vscode.workspace.getConfiguration('mongolia').get<string>('dapPath', 'mn-dap');

  const serverOptions: ServerOptions = {
    command: lspCommand,
    args: [],
  };
  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: 'file', language: 'mongolia' }],
  };
  client = new LanguageClient('mongolia-lsp', 'Mongolia Language Server', serverOptions, clientOptions);
  client.start();

  const factory: vscode.DebugAdapterDescriptorFactory = {
    createDebugAdapterDescriptor() {
      return new vscode.DebugAdapterExecutable(dapCommand, []);
    },
  };
  context.subscriptions.push(vscode.debug.registerDebugAdapterDescriptorFactory('mn-dap', factory));
}

export function deactivate(): Thenable<void> | undefined {
  return client?.stop();
}
