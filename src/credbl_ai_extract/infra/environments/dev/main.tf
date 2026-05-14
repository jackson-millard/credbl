terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
  profile = "local-app"
}

resource "aws_s3_bucket" "pdf_bucket" {
  bucket = "${var.app_name}-${var.environment}-${var.pdf_bucket_name}"
}

resource "aws_sqs_queue" "pdf_dlq" {
  name                      = "${var.app_name}-${var.environment}-pdf-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "pdf_queue" {
  name                       = "${var.app_name}-${var.environment}-pdf-queue"
  visibility_timeout_seconds = 600

  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.pdf_dlq.arn
    maxReceiveCount     = 8
  })
}

resource "aws_sqs_queue_policy" "allow_s3_send" {
  queue_url = aws_sqs_queue.pdf_queue.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "AllowS3ToSendMessages"
        Effect    = "Allow"
        Principal = {
          Service = "s3.amazonaws.com"
        }
        Action   = "sqs:SendMessage"
        Resource = aws_sqs_queue.pdf_queue.arn
        Condition = {
          ArnEquals = {
            "aws:SourceArn" = aws_s3_bucket.pdf_bucket.arn
          }
        }
      }
    ]
  })
}

resource "aws_s3_bucket_notification" "pdf_upload_notification" {
  bucket = aws_s3_bucket.pdf_bucket.id

  queue {
    queue_arn     = aws_sqs_queue.pdf_queue.arn
    events        = ["s3:ObjectCreated:*"]
    filter_prefix = "uploads/"
    filter_suffix = ".pdf"
  }

  queue {
    queue_arn     = aws_sqs_queue.pdf_queue.arn
    events        = ["s3:ObjectCreated:*"]
    filter_prefix = "uploads/"
    filter_suffix = ".doc"
  }

  queue {
    queue_arn     = aws_sqs_queue.pdf_queue.arn
    events        = ["s3:ObjectCreated:*"]
    filter_prefix = "uploads/"
    filter_suffix = ".docx"
  }

  queue {
    queue_arn     = aws_sqs_queue.pdf_queue.arn
    events        = ["s3:ObjectCreated:*"]
    filter_prefix = "uploads/"
    filter_suffix = ".csv"
  }

  depends_on = [aws_sqs_queue_policy.allow_s3_send]
}