import * as vscode from "vscode";
import { LanguageClient, ServerOptions, LanguageClientOptions } from "vscode-languageclient/node";

let client: LanguageClient | undefined;

export function activate(context: vscode.ExtensionContext): void {
  const cfg = vscode.workspace.getConfiguration("mongolia");
  const command = cfg.get<string>("compilerPath", "mn");

  const serverOptions: ServerOptions = {
    command,
    args: ["lsp"],
  };

  const clientOptions: LanguageClientOptions = {
    documentSelector: [{ scheme: "file", language: "mongolia" }],
  };

  client = new LanguageClient("mongolia-lsp", "Mongolia Language Server", serverOptions, clientOptions);
  client.start();

  const factory: vscode.DebugAdapterDescriptorFactory = {
    createDebugAdapterDescriptor(): vscode.ProviderResult<vscode.DebugAdapterDescriptor> {
      return new vscode.DebugAdapterExecutable(command, ["debug", "--dap"]);
    },
  };
  context.subscriptions.push(vscode.debug.registerDebugAdapterDescriptorFactory("mongolia-dap", factory));
}

export function deactivate(): Thenable<void> | undefined {
  return client ? client.stop() : undefined;
}
