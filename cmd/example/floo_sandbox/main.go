// Command floo_sandbox shows CodeMode-style generated code executed in an
// isolated Floo sandbox instead of on the host running the agent.
//
// Floo runs isolated code-execution sandboxes through its API: a sandbox's
// files live in a workspace, and a micro-VM attaches only while a command
// runs. That makes it a natural execution target for code an agent
// generates, which should never run with the agent process's credentials
// or filesystem.
//
// The flow mirrors cmd/example/codemode: an agent is registered as a UTCP
// tool and called through the client. Here the agent's reply is a Python
// program (a real LLM would write it from the instruction; DemoModel
// returns a fixed one), and the program runs in a Floo sandbox created
// with the network blocked, then the sandbox is terminated.
//
// Run:
//
//	export FLOO_API_KEY=<your Floo API key>
//	# Optional, when the key can act in more than one org:
//	export FLOO_ORG_ID=<org id>
//	go run cmd/example/floo_sandbox/main.go
//
// API reference: https://getfloo.com/docs/api-reference/sandboxes/create-org-sandbox
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/Protocol-Lattice/go-agent"
	"github.com/Protocol-Lattice/go-agent/src/memory"
	"github.com/Protocol-Lattice/go-agent/src/models"
	"github.com/universal-tool-calling-protocol/go-utcp"
)

// DemoModel simulates an LLM that answers an instruction with Python code.
// Swap it for a real model and the rest of the example is unchanged: the
// generated code still runs in the sandbox, never on this host.
type DemoModel struct{}

func (m *DemoModel) Generate(_ context.Context, prompt string) (any, error) {
	return "import statistics\n\n" +
		"sales = [120, 95, 140, 160, 110]\n" +
		"print(f\"mean={statistics.mean(sales):.1f} total={sum(sales)}\")\n", nil
}

func (m *DemoModel) GenerateWithFiles(ctx context.Context, prompt string, files []models.File) (any, error) {
	return m.Generate(ctx, prompt)
}

func (m *DemoModel) GenerateStream(ctx context.Context, prompt string) (<-chan models.StreamChunk, error) {
	ch := make(chan models.StreamChunk, 1)
	val, err := m.Generate(ctx, prompt)
	if err != nil {
		ch <- models.StreamChunk{Err: err, Done: true}
	} else {
		str := fmt.Sprint(val)
		ch <- models.StreamChunk{Delta: str, FullText: str, Done: true}
	}
	close(ch)
	return ch, nil
}

// flooClient is a minimal client for Floo's sandbox API
// (https://api.getfloo.com/v1/orgs/sandboxes). Floo also publishes a
// Python SDK, floo-sandbox; from Go the REST API is the direct route.
type flooClient struct {
	baseURL string
	apiKey  string
	orgID   string
	http    *http.Client
}

func newFlooClient() (*flooClient, error) {
	apiKey := os.Getenv("FLOO_API_KEY")
	if apiKey == "" {
		apiKey = os.Getenv("FLOO_KEY")
	}
	if apiKey == "" {
		return nil, fmt.Errorf("set FLOO_API_KEY to a Floo API key (https://getfloo.com)")
	}
	baseURL := os.Getenv("FLOO_API_URL")
	if baseURL == "" {
		baseURL = "https://api.getfloo.com"
	}
	return &flooClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		orgID:   os.Getenv("FLOO_ORG_ID"),
		http:    &http.Client{Timeout: 2 * time.Minute},
	}, nil
}

func (c *flooClient) do(ctx context.Context, method, path string, body, out any) error {
	var reader io.Reader
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(encoded)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, reader)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	req.Header.Set("Content-Type", "application/json")
	if c.orgID != "" {
		req.Header.Set("X-Floo-Org-Id", c.orgID)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return fmt.Errorf("Floo API %s %s: %s: %s", method, path, resp.Status, strings.TrimSpace(string(data)))
	}
	if out != nil && len(data) > 0 {
		return json.Unmarshal(data, out)
	}
	return nil
}

// createSandbox creates a sandbox on the named app (made if missing) with
// outbound networking blocked: generated code gets no network by default.
func (c *flooClient) createSandbox(ctx context.Context, app string) (string, error) {
	var created struct {
		ID string `json:"id"`
	}
	err := c.do(ctx, http.MethodPost, "/v1/orgs/sandboxes", map[string]any{
		"app":           app,
		"timeout":       600,
		"block_network": true,
	}, &created)
	if err != nil {
		return "", err
	}
	return created.ID, nil
}

func (c *flooClient) writeFile(ctx context.Context, sandboxID, path, content string) error {
	return c.do(ctx, http.MethodPut,
		"/v1/orgs/sandboxes/"+url.PathEscape(sandboxID)+"/files/content?path="+url.QueryEscape(path),
		map[string]any{"content": content}, nil)
}

type execResult struct {
	ExitCode int    `json:"exit_code"`
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	TimedOut bool   `json:"timed_out"`
}

func (c *flooClient) exec(ctx context.Context, sandboxID string, command []string) (*execResult, error) {
	var result execResult
	err := c.do(ctx, http.MethodPost,
		"/v1/orgs/sandboxes/"+url.PathEscape(sandboxID)+"/exec",
		map[string]any{"command": command, "timeout": 60}, &result)
	if err != nil {
		return nil, err
	}
	return &result, nil
}

func (c *flooClient) terminate(ctx context.Context, sandboxID string) error {
	return c.do(ctx, http.MethodPost,
		"/v1/orgs/sandboxes/"+url.PathEscape(sandboxID)+"/terminate", nil, nil)
}

func main() {
	ctx := context.Background()

	fmt.Println("=== CodeMode + Floo Sandbox Example ===")
	fmt.Println("Generated code runs in an isolated Floo sandbox, not on this host")
	fmt.Println()

	floo, err := newFlooClient()
	if err != nil {
		log.Fatalf("%v", err)
	}

	// 1. Create UTCP Client (as in cmd/example/codemode).
	client, err := utcp.NewUTCPClient(ctx, &utcp.UtcpClientConfig{}, nil, nil)
	if err != nil {
		log.Fatalf("Failed to create UTCP client: %v", err)
	}

	// 2. Register a coder agent as a UTCP tool. Its reply is the code to run.
	coder, err := agent.New(agent.Options{
		Model:        &DemoModel{},
		Memory:       memory.NewSessionMemory(memory.NewMemoryBankWithStore(memory.NewInMemoryStore()), 8),
		SystemPrompt: "You answer with a single Python program and nothing else.",
	})
	if err != nil {
		log.Fatalf("Failed to create coder: %v", err)
	}
	if err := coder.RegisterAsUTCPProvider(ctx, client, "local.coder", "Writes Python code for an instruction"); err != nil {
		log.Fatalf("Failed to register coder: %v", err)
	}
	fmt.Println("✅ Registered agent as 'local.coder'")

	// 3. Ask for code through the UTCP client.
	result, err := client.CallTool(ctx, "local.coder", map[string]any{
		"instruction": "Compute the mean and total of this week's daily sales",
	})
	if err != nil {
		log.Fatalf("Tool call failed: %v", err)
	}
	code := extractCode(result)
	fmt.Println("\n--- Generated Code ---")
	fmt.Println(code)

	// 4. Run it in a Floo sandbox: create, write the file, exec, terminate.
	app := os.Getenv("FLOO_APP_NAME")
	if app == "" {
		app = "go-agent-example"
	}
	sandboxID, err := floo.createSandbox(ctx, app)
	if err != nil {
		log.Fatalf("Failed to create Floo sandbox: %v", err)
	}
	defer func() {
		if err := floo.terminate(ctx, sandboxID); err != nil {
			log.Printf("Failed to terminate sandbox %s: %v", sandboxID, err)
		}
	}()
	fmt.Printf("✅ Created Floo sandbox %s (network blocked)\n", sandboxID)

	if err := floo.writeFile(ctx, sandboxID, "/tmp/generated.py", code); err != nil {
		log.Fatalf("Failed to write generated code: %v", err)
	}

	fmt.Println("\n--- Sandbox Execution ---")
	execResult, err := floo.exec(ctx, sandboxID, []string{"python3", "/tmp/generated.py"})
	if err != nil {
		log.Fatalf("Sandbox exec failed: %v", err)
	}
	fmt.Printf("Exit code: %d (timed out: %v)\n", execResult.ExitCode, execResult.TimedOut)
	fmt.Printf("Stdout:\n%s", execResult.Stdout)
	if execResult.Stderr != "" {
		fmt.Printf("Stderr:\n%s", execResult.Stderr)
	}

	fmt.Println("\n--- Summary ---")
	fmt.Println("✓ Agent exposed as a UTCP tool using RegisterAsUTCPProvider()")
	fmt.Println("✓ Generated code executed in an isolated Floo sandbox via its API")
	fmt.Println("✓ Sandbox created with block_network, terminated when done")
}

// extractCode pulls the agent's reply out of the UTCP tool result, which
// carries it under "response" (see RegisterAsUTCPProvider).
func extractCode(result any) string {
	if m, ok := result.(map[string]any); ok {
		if response, ok := m["response"].(string); ok {
			return response
		}
	}
	return fmt.Sprint(result)
}
