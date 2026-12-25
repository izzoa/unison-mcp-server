# Docker Deployment Guide

This guide covers deploying Unison MCP Server using Docker and Docker Compose for production environments.

## Quick Start

1. **Clone the repository**:
   ```bash
   git clone https://github.com/izzoa/unison-mcp-server.git
   cd unison-mcp-server
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Deploy with Docker Compose**:
   ```bash
   # Linux/macOS
   ./docker/scripts/deploy.sh
   
   # Windows PowerShell
   .\docker\scripts\deploy.ps1
   ```

## Environment Configuration

### Required API Keys

At least one API key must be configured in your `.env` file:

```env
# Google Gemini (Recommended)
GEMINI_API_KEY=your_gemini_api_key_here

# OpenAI
OPENAI_API_KEY=your_openai_api_key_here

# Anthropic (Claude) - native Messages API
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# X.AI GROK
XAI_API_KEY=your_xai_api_key_here

# OpenRouter (unified access)
OPENROUTER_API_KEY=your_openrouter_api_key_here

# Additional providers
DIAL_API_KEY=your_dial_api_key_here
DIAL_API_HOST=your_dial_host
```

### Optional Configuration

```env
# Default model selection
DEFAULT_MODEL=auto

# Logging
LOG_LEVEL=INFO

# Advanced settings
DEFAULT_THINKING_MODE_THINKDEEP=high
DISABLED_TOOLS=
MAX_MCP_OUTPUT_TOKENS=

# Timezone
TZ=UTC
```

## Deployment Scripts

### Linux/macOS Deployment

Use the provided bash script for robust deployment:

```bash
./docker/scripts/deploy.sh
```

**Features:**
- ✅ Environment validation
- ✅ Exponential backoff health checks
- ✅ Automatic log management
- ✅ Service status monitoring

### Windows PowerShell Deployment

Use the PowerShell script for Windows environments:

```powershell
.\docker\scripts\deploy.ps1
```

**Additional Options:**
```powershell
# Skip health check
.\docker\scripts\deploy.ps1 -SkipHealthCheck

# Custom timeout
.\docker\scripts\deploy.ps1 -HealthCheckTimeout 120
```

## Docker Architecture

### Multi-Stage Build

The Dockerfile uses a multi-stage build for optimal image size:

1. **Builder Stage**: Installs dependencies and creates virtual environment
2. **Runtime Stage**: Copies only necessary files for minimal footprint

### Security Features

- **Non-root user**: Runs as `unisonuser` (UID/GID 1000)
- **Read-only filesystem**: Container filesystem is immutable
- **No new privileges**: Prevents privilege escalation
- **Secure tmpfs**: Temporary directories with strict permissions

### Resource Management

Default resource limits:
```yaml
deploy:
  resources:
    limits:
      memory: 512M
      cpus: '0.5'
    reservations:
      memory: 256M
      cpus: '0.25'
```

## Service Management

### Starting the Service

```bash
# Start in background
docker-compose up -d

# Start with logs
docker-compose up
```

### Monitoring

```bash
# View service status
docker-compose ps

# Follow logs
docker-compose logs -f unison-mcp

# View health status
docker inspect unison-mcp-server --format='{{.State.Health.Status}}'
```

### Stopping the Service

```bash
# Graceful stop
docker-compose down

# Force stop
docker-compose down --timeout 10
```

## Health Checks

The container includes comprehensive health checks:

- **Process check**: Verifies server.py is running
- **Import check**: Validates critical Python modules
- **Directory check**: Ensures log directory is writable
- **Environment check**: Confirms at least one provider API key is set and is at least 10 characters long (no network call is made, so it does not prove the keys work)

Health check configuration:
```yaml
healthcheck:
  test: ["CMD", "python", "/usr/local/bin/healthcheck.py"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 40s
```

## Persistent Data

### Volumes

- **Logs**: `./logs:/app/logs` - Application logs
- **Config**: `unison-mcp-config:/app/conf` - Configuration persistence
- **Data**: `unison-mcp-data:/app/.unison` - Batch store (`batches.db`), SQLite conversation storage and `clink_attempts` files (`attempts/`)
- **Time sync**: `/etc/localtime:/etc/localtime:ro` - Host timezone sync

**Note:** The `unison-mcp-config` is a named Docker volume that persists configuration data between container restarts. All data placed in `/app/conf` inside the container is preserved thanks to this persistent volume. This applies to both `docker-compose run` and `docker-compose up` commands.

### Batch Store and SQLite Storage

`execution_mode="batch"` (chat and consensus) keeps its records in a SQLite file so a `batch_handle` survives a restart, and `STORAGE_BACKEND=sqlite` writes conversations to another. The compose file runs the container with a read-only root filesystem, so both live on the named volume `unison-mcp-data`, mounted at `/app/.unison`. The image creates that directory owned by the runtime user (`unisonuser`), and Docker gives a new named volume the same ownership on first use.

- `BATCH_STORE_PATH` defaults to `/app/.unison/batches.db` in `docker-compose.yml`. Override it only with a path inside the container that is on a writable mount.
- `STORAGE_SQLITE_PATH` defaults to `.unison/conversations.db` relative to the working directory `/app`, which is also on the volume.
- Batch execution needs `OPENROUTER_API_KEY`; see [batch](tools/batch.md).
- The store holds prompts and generated text in plaintext, so treat the volume like any other secret-bearing data. Remove it with `docker compose down -v`.

With `docker run` (Options 1 and 3 below) nothing is mounted at `/app/.unison` unless you add it. The directory is still writable (inside the container's own layer, so records disappear with `--rm`); add `-v unison-mcp-data:/app/.unison` to keep them. Do not carry a host path such as `BATCH_STORE_PATH=/Users/you/...` from your `.env` into the container: with `--env-file` it would point at a directory that does not exist there. Unset it, or set `-e BATCH_STORE_PATH=/app/.unison/batches.db`.

### Which variables Compose forwards

`docker-compose.yml` forwards only the variables listed in its `environment:` section: the API keys, `DEFAULT_MODEL`, `LOG_LEVEL`, the conversation, storage, batch, `CLINK_*` and `CIRCUIT_*` variables, and a few others. Anything else in `.env` (for example `*_ALLOWED_MODELS`) is not passed through unless you add it to that list or add `env_file: .env` to the service. Variables written as a bare name (`- BATCH_RETENTION_DAYS`) are forwarded only when you set them in your shell or in `.env`; when unset, the container leaves them undefined and the code default applies.

`clink` launches the external CLIs (Gemini CLI, Codex, and so on) inside the container, and none of them ship in the image, so `CLINK_*` settings only matter for an image you extend with those CLIs.

### clink_attempts in Docker

[`clink_attempts`](tools/clink_attempts.md) does not work in the image as shipped: **it has no `git` and no CLIs**. The
tool is not listed until `git` is added (the server log says so), and it needs the CLIs as `clink` does.

- In an image you extend, `docker-compose.yml` sets `CLINK_ATTEMPTS_DIR` to `/app/.unison/attempts` on the
  `unison-mcp-data` volume, unless you set it yourself. A host path from your `.env` would not exist in the container.
- With `docker run` you have to set it to a writable folder, because the container's user has no home folder for the
  default: for example `-e CLINK_ATTEMPTS_DIR=/app/.unison/attempts -v unison-mcp-data:/app/.unison`.
- The paths in replies, including the `apply` command, are paths inside the container. Worktrees are also registered in
  the repository's own `.git`, so for a repository mounted from the host, the host's git lists paths it cannot see.
- `docker compose down -v` removes the volume, and with it the kept worktrees and patches.

### Log Management

Logs rotate automatically: `mcp_server.log` at 20 MB with 5 backups and `mcp_activity.log` at 10 MB with 2 backups. These limits are fixed in the server and are not configurable by environment variable.

The container writes to `/app/logs`. To keep the logs elsewhere on the host, mount another folder there. Do not pass a
host path as `UNISON_LOG_DIR` with `--env-file`: the container cannot create it, so there would be no log files.

## Networking

### Default Configuration

- **Network**: `unison-network` (bridge)
- **Subnet**: `172.20.0.0/16`
- **Isolation**: Container runs in isolated network

### Port Exposure

By default, no ports are exposed. The MCP server communicates via stdio when used with Claude Desktop or other MCP clients.

For external access (advanced users):
```yaml
ports:
  - "3000:3000"  # Add to service configuration if needed
```

## Troubleshooting

### Common Issues

**1. Health check failures:**
```bash
# Check logs
docker-compose logs unison-mcp

# Manual health check
docker exec unison-mcp-server python /usr/local/bin/healthcheck.py
```

**2. Permission errors:**
```bash
# Fix log directory permissions
sudo chown -R 1000:1000 ./logs
```

**3. Environment variables not loaded:**
```bash
# Verify .env file exists and is readable
ls -la .env
cat .env
```

**4. API key validation errors:**
```bash
# Check environment variables in container
docker exec unison-mcp-server env | grep -E "(GEMINI|OPENAI|XAI)"
```

### Debug Mode

Enable verbose logging for troubleshooting:

```env
LOG_LEVEL=DEBUG
```

## Production Considerations

### Security

1. **Use Docker secrets** for API keys in production:
   ```yaml
   secrets:
     gemini_api_key:
       external: true
   ```

2. **Enable AppArmor/SELinux** if available

3. **Regular security updates**:
   ```bash
   docker-compose pull
   docker-compose up -d
   ```

### Monitoring

Consider integrating with monitoring solutions:

- **Prometheus**: Health check metrics
- **Grafana**: Log visualization
- **AlertManager**: Health status alerts

### Backup

Backup persistent volumes:
```bash
# Backup configuration
docker run --rm -v unison-mcp-config:/data -v $(pwd):/backup alpine tar czf /backup/config-backup.tar.gz -C /data .

# Restore configuration
docker run --rm -v unison-mcp-config:/data -v $(pwd):/backup alpine tar xzf /backup/config-backup.tar.gz -C /data
```

## Performance Tuning

### Resource Optimization

Adjust limits based on your workload:

```yaml
deploy:
  resources:
    limits:
      memory: 1G        # Increase for heavy workloads
      cpus: '1.0'       # More CPU for concurrent requests
```

### Memory Management

Monitor memory usage:
```bash
docker stats unison-mcp-server
```

Adjust Python memory settings if needed:
```env
PYTHONMALLOC=pymalloc
MALLOC_ARENA_MAX=2
```

## Integration with Claude Desktop

Configure Claude Desktop to use the containerized server. **Choose one of the configurations below based on your needs:**

### Option 1: Direct Docker Run (Recommended)

**The simplest and most reliable option for most users.**

```json
{
  "mcpServers": {
    "unison-mcp": {
      "command": "docker",
      "args": [
        "run",
        "--rm",
        "-i",
        "--env-file",
        "/absolute/path/to/unison-mcp-server/.env",
        "-v",
        "/absolute/path/to/unison-mcp-server/logs:/app/logs",
        "unison-mcp-server:latest"
      ]
    }
  }
}
```

**Exemple Windows** :
```json
{
  "mcpServers": {
    "unison-mcp": {
      "command": "docker",
      "args": [
        "run",
        "--rm",
        "-i",
        "--env-file",
        "C:/path/to/unison-mcp-server/.env",
        "-v",
        "C:/path/to/unison-mcp-server/logs:/app/logs",
        "unison-mcp-server:latest"
      ]
    }
  }
}
```

### Option 2: Docker Compose Run (one-shot, uses docker-compose.yml)

**To use the advanced configuration from docker-compose.yml without a persistent container.**

```json
{
  "mcpServers": {
    "unison-mcp": {
      "command": "docker-compose",
      "args": [
        "-f", "/absolute/path/to/unison-mcp-server/docker-compose.yml",
        "run", "--rm", "unison-mcp"
      ]
    }
  }
}
```

### Option 3: Inline Environment Variables (Advanced)

**For highly customized needs.**

```json
{
  "mcpServers": {
    "unison-mcp": {
      "command": "docker",
      "args": [
        "run",
        "--rm",
        "-i",
        "-e", "GEMINI_API_KEY=your_key_here",
        "-e", "LOG_LEVEL=INFO",
        "-e", "DEFAULT_MODEL=auto",
        "-v", "/path/to/logs:/app/logs",
        "unison-mcp-server:latest"
      ]
    }
  }
}
```

### Configuration Notes

**Important notes:**
- Replace `/absolute/path/to/unison-mcp-server` with the actual path to your project.
- Always use forward slashes `/` for Docker volumes, even on Windows.
- Ensure the `.env` file exists and contains your API keys.
- **Persistent volumes**: Docker Compose options (Options 2) automatically use the `unison-mcp-config` named volume for persistent configuration storage and the `unison-mcp-data` named volume for the batch store and SQLite conversation storage.

**Environment file requirements:**
```env
# At least one API key is required
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
# ... other keys
```

**Troubleshooting:**
- If Option 1 fails: check that the Docker image exists (`docker images unison-mcp-server`).
- If Option 2 fails: verify the compose file path and ensure the service is not already in use.
- Permission issues: make sure the `logs` folder is writable.

## Advanced Configuration

### Custom Networks

For complex deployments:
```yaml
networks:
  unison-network:
    driver: bridge
      ipam:
        config:
          - subnet: 172.20.0.0/16
            gateway: 172.20.0.1
```

### Multiple Instances

Run multiple instances with different configurations:
```bash
# Copy compose file
cp docker-compose.yml docker-compose.dev.yml

# Modify service names and ports
# Deploy with custom compose file
docker-compose -f docker-compose.dev.yml up -d
```

## Migration and Updates

### Updating the Server

```bash
# Pull latest changes
git pull origin main

# Rebuild and restart
docker-compose down
docker-compose build --no-cache
./docker/scripts/deploy.sh
```

### Data Migration

When upgrading, configuration is preserved in the named volume `unison-mcp-config`.

For major version upgrades, check the [CHANGELOG](../CHANGELOG.md) for breaking changes.

## Support

For any questions, open an issue on GitHub or consult the official documentation.


---

**Next Steps:**
- Review the [Configuration Guide](configuration.md) for detailed environment variable options
- Check [Advanced Usage](advanced-usage.md) for custom model configurations
- See [Troubleshooting](troubleshooting.md) for common issues and solutions
