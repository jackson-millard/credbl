# PostgreSQL (RDS) for app metadata (uploads, multi-tenant dedupe).
# Uses the account default VPC and subnets (typical for dev). For production,
# prefer a dedicated VPC module and private subnets only.

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_db_subnet_group" "app" {
  name       = "${var.app_name}-${var.environment}-db-subnets"
  subnet_ids = data.aws_subnets.default.ids

  tags = {
    Name        = "${var.app_name}-${var.environment}-db-subnets"
    Environment = var.environment
  }
}

resource "aws_security_group" "rds_postgres" {
  name        = "${var.app_name}-${var.environment}-rds-postgres"
  description = "PostgreSQL access for ${var.app_name} ${var.environment}"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "PostgreSQL"
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = var.db_allowed_cidrs
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name        = "${var.app_name}-${var.environment}-rds-postgres"
    Environment = var.environment
  }
}

resource "aws_db_instance" "postgres" {
  identifier = "${var.app_name}-${var.environment}-postgres"

  engine            = "postgres"
  engine_version    = var.db_engine_version
  instance_class    = var.db_instance_class
  allocated_storage = var.db_allocated_storage
  # Omit max_allocated_storage when 0 to disable autoscaling
  max_allocated_storage = var.db_max_allocated_storage > 0 ? var.db_max_allocated_storage : null
  storage_type          = "gp3"
  storage_encrypted    = true

  db_name  = var.db_name
  username = var.db_username
  # Password stored in AWS Secrets Manager; retrieve ARN from db_master_user_secret_arn output
  manage_master_user_password = true

  db_subnet_group_name   = aws_db_subnet_group.app.name
  vpc_security_group_ids = [aws_security_group.rds_postgres.id]

  publicly_accessible          = var.db_publicly_accessible
  skip_final_snapshot          = true
  deletion_protection          = var.db_deletion_protection
  apply_immediately            = var.db_apply_immediately
  backup_retention_period      = var.db_backup_retention_days
  auto_minor_version_upgrade   = true
  performance_insights_enabled = var.db_performance_insights_enabled

  tags = {
    Name        = "${var.app_name}-${var.environment}-postgres"
    Environment = var.environment
  }
}
