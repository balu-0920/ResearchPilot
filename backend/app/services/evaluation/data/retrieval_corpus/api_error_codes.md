# Service Error Codes

## Client errors
ERR-4012 means the access token has expired and the client must sign in again. ERR-4290 means the caller exceeded the rate limit and should wait for the number of seconds given in the Retry-After header before sending another request. ERR-4220 means a field failed validation.

## Server errors
ERR-5031 means the vector search service is temporarily unavailable; the question is saved and can be asked again later. ERR-5002 means the language model provider returned an error.

## Retry behaviour
The command line client retries failed calls automatically. The flag --max-retries sets how many times, and its default is 3. The flag --backoff-seconds sets the first delay, which doubles after each attempt.

## Reporting a problem
When contacting support, include the reference identifier shown in the error message. It identifies the request in the logs without exposing any document content.
