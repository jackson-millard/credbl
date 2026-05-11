# ECS Fargate (no EC2 capacity to manage) + ALB for the FastAPI container.
# Build and push an image to ECR (see dev README), then deploy.

locals {
  api_container_name = "api"
  api_container_port = 8080
  # Only username/password come from the RDS master secret JSON. Host/port/db name are set from
  # Terraform (same source of truth as RDS) because some Secrets Manager payloads omit `host` (or
  # other keys), which breaks ECS `valueFrom` JSON key extraction with ResourceInitializationError.
  db_secret_arn = aws_db_instance.postgres.master_user_secret[0].secret_arn
  db_secrets = [
    { name = "PGUSER", valueFrom = "${local.db_secret_arn}:username::" },
    { name = "PGPASSWORD", valueFrom = "${local.db_secret_arn}:password::" },
  ]
  api_secrets = concat(local.db_secrets, local.app_secret_entries)
}

resource "aws_ecr_repository" "api" {
  name                 = "${var.app_name}-${var.environment}-api"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_cloudwatch_log_group" "ecs_api" {
  name              = "/ecs/${var.app_name}-${var.environment}-api"
  retention_in_days = 7
}

resource "aws_iam_role" "ecs_execution" {
  name = "${var.app_name}-${var.environment}-ecs-execution"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Principal = { Service = "ecs-tasks.amazonaws.com" }
        Action    = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_execution_managed" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# Required for container `secrets` (Secrets Manager valueFrom) — not covered by AmazonECSTaskExecutionRolePolicy.
resource "aws_iam_role_policy" "ecs_execution_secrets" {
  name = "${var.app_name}-${var.environment}-ecs-execution-secrets"
  role = aws_iam_role.ecs_execution.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "SecretsManagerInjectedEnv"
        Effect   = "Allow"
        Action   = "secretsmanager:GetSecretValue"
        Resource = concat(
          [local.db_secret_arn],
          [for s in values(aws_secretsmanager_secret.app_env) : s.arn],
        )
      },
    ]
  })
}

resource "aws_iam_role" "ecs_task" {
  name = "${var.app_name}-${var.environment}-ecs-task"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Principal = { Service = "ecs-tasks.amazonaws.com" }
        Action    = "sts:AssumeRole"
      }
    ]
  })
}

resource "aws_iam_role_policy" "ecs_task_app" {
  name = "${var.app_name}-${var.environment}-ecs-task-app"
  role = aws_iam_role.ecs_task.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "S3PdfBucket"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.pdf_bucket.arn,
          "${aws_s3_bucket.pdf_bucket.arn}/*",
        ]
      },
      {
        Sid    = "SqsPdfQueue"
        Effect = "Allow"
        Action = [
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:GetQueueAttributes",
          "sqs:GetQueueUrl",
          "sqs:ChangeMessageVisibility",
        ]
        Resource = aws_sqs_queue.pdf_queue.arn
      },
    ]
  })
}

resource "aws_security_group" "alb" {
  name        = "${var.app_name}-${var.environment}-alb"
  description = "HTTP to ALB"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "HTTP"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = var.ecs_alb_ingress_cidrs
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.app_name}-${var.environment}-alb"
  }
}

resource "aws_security_group" "ecs_tasks" {
  name        = "${var.app_name}-${var.environment}-ecs-tasks"
  description = "ECS tasks (FastAPI)"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description     = "App port from ALB"
    from_port       = local.api_container_port
    to_port         = local.api_container_port
    protocol        = "tcp"
    security_groups = [aws_security_group.alb.id]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.app_name}-${var.environment}-ecs-tasks"
  }
}

resource "aws_security_group_rule" "rds_from_ecs" {
  type                     = "ingress"
  description              = "PostgreSQL from ECS tasks"
  from_port                = 5432
  to_port                  = 5432
  protocol                 = "tcp"
  source_security_group_id = aws_security_group.ecs_tasks.id
  security_group_id        = aws_security_group.rds_postgres.id
}

resource "aws_lb" "api" {
  name               = "${var.app_name}-${var.environment}-alb"
  internal           = false
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb.id]
  subnets            = data.aws_subnets.default.ids

  tags = {
    Name = "${var.app_name}-${var.environment}-alb"
  }
}

resource "aws_lb_target_group" "api" {
  name        = "${var.app_name}-${var.environment}-tg"
  port        = local.api_container_port
  protocol    = "HTTP"
  vpc_id      = data.aws_vpc.default.id
  target_type = "ip"

  health_check {
    enabled             = true
    path                = "/health"
    healthy_threshold   = 2
    unhealthy_threshold = 3
    timeout             = 5
    interval            = 30
    matcher             = "200"
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.api.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }
}

resource "aws_ecs_cluster" "app" {
  name = "${var.app_name}-${var.environment}-cluster"
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.app_name}-${var.environment}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.ecs_cpu
  memory                   = var.ecs_memory
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  container_definitions = jsonencode([
    {
      name  = local.api_container_name
      image = "${aws_ecr_repository.api.repository_url}:${var.ecs_container_image_tag}"

      essential = true

      portMappings = [
        {
          containerPort = local.api_container_port
          hostPort      = local.api_container_port
          protocol      = "tcp"
        }
      ]

      environment = [
        { name = "AWS_DEFAULT_REGION", value = var.aws_region },
        { name = "AWS_REGION", value = var.aws_region },
        { name = "CREDBL_S3_BUCKET", value = aws_s3_bucket.pdf_bucket.bucket },
        { name = "CREDBL_S3_PREFIX", value = "uploads" },
        { name = "GEMINI_MODEL", value = "gemini-2.5-flash" },
        { name = "GEMINI_EMBEDDING_MODEL", value = "gemini-embedding-001" },
        { name = "CREDBL_PDF_QUEUE_NAME", value = aws_sqs_queue.pdf_queue.name },
        { name = "CREDBL_VECTORDB_URL", value = "https://6d55233c-c9e5-41f9-811b-413398f3fa65.us-east-2-0.aws.cloud.qdrant.io:6333" },
        { name = "CREDBL_VECTORDB_COLLECTION", value = "credbl_doc_chunks" },
        { name = "CREDBL_WORKER_BATCH_SIZE", value = "1" },
        { name = "CREDBL_WORKER_WAIT_SECONDS", value = "20" },
        { name = "CREDBL_WORKER_VISIBILITY_TIMEOUT_SECONDS", value = "60" },
        { name = "CREDBL_WORKER_LOG_LEVEL", value = "INFO" },
        { name = "CREDBL_START_WORKER_WITH_SERVER", value = tostring(var.ecs_start_worker_with_server) },
        { name = "CREDBL_RAG_TOP_K", value = "15" },
        { name = "CREDBL_RAG_SIMILARITY_CUTOFF", value = "0.25" },
        { name = "CREDBL_RAG_FINAL_TOP_K", value = "15" },
        { name = "CREDBL_RAG_MAX_HISTORY_TURNS", value = "16" },
        { name = "CREDBL_RAG_HYBRID_ENABLED", value = "true" },
        { name = "CREDBL_RAG_RERANK_ENABLED", value = "false" },
        { name = "CREDBL_RAG_RERANK_PROVIDER", value = "lexical" },
        { name = "CREDBL_RAG_RERANK_TOP_N", value = "15" },
        { name = "CREDBL_RAG_RERANK", value = "false" },
        { name = "CREDBL_RAG_HYBRID", value = "true" },
        { name = "CREDBL_RAG_CONTEXT_WINDOW", value = "20000" },
        { name = "CREDBL_LLAMA_PARSE_RESULT_TYPE", value = "markdown" },
        { name = "CREDBL_DEFAULT_TENANT_ID", value = "credbl" },
        { name = "PGSSLMODE", value = "require" },
        { name = "PGHOST", value = aws_db_instance.postgres.address },
        { name = "PGPORT", value = tostring(aws_db_instance.postgres.port) },
        { name = "PGDATABASE", value = aws_db_instance.postgres.db_name },
        { name = "CREDBL_RUN_MIGRATIONS_ON_STARTUP", value = tostring(var.ecs_run_migrations_on_startup) },
        { name = "CLERK_JWT_AUDIENCE", value = var.ecs_clerk_jwt_audience },
        { name = "CLERK_AUTHORIZED_PARTIES", value = var.ecs_clerk_authorized_parties },
        {
          name  = "CREDBL_CORS_ORIGINS"
          value = join(",", concat(["https://${aws_cloudfront_distribution.frontend.domain_name}"], var.ecs_cors_extra_origins))
        },
      ]

      secrets = local.api_secrets

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = aws_cloudwatch_log_group.ecs_api.name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = "api"
        }
      }
    }
  ])
}

resource "aws_ecs_service" "api" {
  name            = "${var.app_name}-${var.environment}-api"
  cluster         = aws_ecs_cluster.app.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.ecs_desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.ecs_tasks.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = local.api_container_name
    container_port   = local.api_container_port
  }

  depends_on = [aws_lb_listener.http]
}
