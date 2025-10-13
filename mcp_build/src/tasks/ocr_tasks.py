# src/tasks/ocr_tasks.py
from __future__ import annotations

import uuid
from typing import Optional

from src.worker import app, ResilientTask
from src.schemas.job import JobStateEnum
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.tasks.loop import run as _run
import structlog

log = structlog.get_logger(__name__)

# Import OCR service
from src.services.real.ocr_service_real import RealOCRService

async def async_process_image_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    image_data: str,
    include_caption: bool = True
) -> None:
    """Process an image with OCR and optionally generate a caption."""
    job_uuid = uuid.UUID(job_id)
    user_uuid = uuid.UUID(user_id)
    conversation_uuid = uuid.UUID(conversation_id)
    
    try:
        # Initialize OCR service
        ocr_service = RealOCRService()
        
        # Process the image
        if include_caption:
            result = await ocr_service.process_image_with_caption(image_data)
            extracted_text = result["text"]
            caption = result["caption"]
            confidence = result["confidence"]
        else:
            extracted_text = await ocr_service.extract_text_from_image(image_data)
            caption = ""
            confidence = 0.0
        
        # Prepare the response message
        if extracted_text.strip():
            response_message = f"I can see the following text in the image:\n\n{extracted_text}"
            if caption and include_caption:
                response_message += f"\n\nImage description: {caption}"
        else:
            response_message = "I couldn't extract any text from this image."
            if caption and include_caption:
                response_message += f" However, I can describe what I see: {caption}"
        
        # Update job status and add message to conversation
        async with get_redis_context() as redis_client, get_db_session() as session:
            db_service = RealDatabaseService(session)
            redis_service = RealRedisService(redis_client)
            
            # Add the assistant's response to the conversation
            await db_service.add_chat_message(
                user_id=user_uuid,
                conversation_id=conversation_uuid,
                role="assistant",
                content=response_message,
                job_id=job_uuid,
            )
            
            # Update Redis with the new message
            await redis_service.add_message_to_history(
                conversation_id=conversation_id,
                message={"role": "assistant", "content": response_message},
            )
            
            # Mark job as completed
            result_payload = {
                "response": response_message,
                "follow_up_prompt": None,
                "ocr_result": {
                    "text": extracted_text,
                    "caption": caption,
                    "confidence": confidence
                }
            }
            
            await db_service.update_job_status(
                job_uuid, JobStateEnum.COMPLETED, result=result_payload
            )
            
            await redis_service.publish_job_update(
                job_uuid,
                {
                    "status": JobStateEnum.COMPLETED.value,
                    "result": result_payload,
                    "user_id": user_id,
                },
            )
            
        log.info("Image processing completed successfully", job_id=job_id)
        
    except Exception as e:
        log.error("Error processing image", job_id=job_id, error=str(e), exc_info=True)
        
        # Update job status with error
        async with get_redis_context() as redis_client, get_db_session() as session:
            db_service = RealDatabaseService(session)
            redis_service = RealRedisService(redis_client)
            
            error_message = f"I encountered an error while processing the image: {str(e)}"
            
            await db_service.add_chat_message(
                user_id=user_uuid,
                conversation_id=conversation_uuid,
                role="assistant",
                content=error_message,
                job_id=job_uuid,
            )
            
            await redis_service.add_message_to_history(
                conversation_id=conversation_id,
                message={"role": "assistant", "content": error_message},
            )
            
            await db_service.update_job_status(
                job_uuid, JobStateEnum.COMPLETED, 
                result={"response": error_message, "follow_up_prompt": None}
            )
            
            await redis_service.publish_job_update(
                job_uuid,
                {
                    "status": JobStateEnum.COMPLETED.value,
                    "result": {"response": error_message, "follow_up_prompt": None},
                    "user_id": user_id,
                },
            )

@app.task(name="process_image_task", base=ResilientTask)
def process_image_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    image_data: str,
    include_caption: bool = True
) -> None:
    """Celery task wrapper for image processing."""
    _run(
        async_process_image_task(
            job_id, user_id, conversation_id, image_data, include_caption
        )
    )
