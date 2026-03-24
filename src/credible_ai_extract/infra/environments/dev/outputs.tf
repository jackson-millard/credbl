output "pdf_bucket_name" {
  value = aws_s3_bucket.pdf_bucket.bucket
}

output "pdf_queue_url" {
  value = aws_sqs_queue.pdf_queue.id
}

output "pdf_queue_arn" {
  value = aws_sqs_queue.pdf_queue.arn
}