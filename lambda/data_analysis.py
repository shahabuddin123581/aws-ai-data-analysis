import json
import boto3
import pandas as pd
import io
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client('s3')
bedrock = boto3.client('bedrock-runtime')


def lambda_handler(event, context):
    try:
        for record in event['Records']:
            bucket = record['s3']['bucket']['name']
            key = record['s3']['object']['key']

            logger.info(f"Processing file: {key}")

            # Read CSV
            obj = s3.get_object(Bucket=bucket, Key=key)
            df = pd.read_csv(
                io.BytesIO(obj['Body'].read()),
                sep=",",
                encoding="utf-8",
                low_memory=False
            )

            # Basic analysis
            rows = df.shape[0]
            cols = df.shape[1]
            sample_data = df.head(5).to_string()

            # Create prompt (IMPORTANT: small input)
            prompt = f"""
You are a data analyst.

Dataset Summary:
- Rows: {rows}
- Columns: {cols}

Sample Data:
{sample_data}

Give 5 insights about this dataset.
"""

            # Correct Bedrock request
            response = bedrock.invoke_model(
                modelId="anthropic.claude-3-haiku-20240307-v1:0",
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 300,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt}
                            ]
                        }
                    ]
                })
            )

            response_body = json.loads(response['body'].read())

            output_text = response_body['content'][0]['text']

            # Save AI output
            s3.put_object(
                Bucket=bucket,
                Key="output/ai_result.txt",
                Body=output_text
            )

            logger.info("AI analysis saved")

        return {"statusCode": 200}

    except Exception as e:
        logger.error(str(e))
        return {"statusCode": 500}