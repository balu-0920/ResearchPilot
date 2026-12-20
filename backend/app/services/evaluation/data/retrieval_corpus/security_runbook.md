# Security Runbook

## Access tokens
Sign-in returns a JSON web token that is valid for 15 minutes. After that the client must authenticate again. Tokens are signed with a secret of at least 32 characters, and a token signed with any other algorithm is rejected.

## Passwords
Passwords are stored only as bcrypt hashes. A wrong email and a wrong password produce the same message so that the response does not reveal which accounts exist.

## Server side request forgery
Web pages are fetched only over http or https. The host name is resolved first and every address is checked, and private, loopback and link-local ranges are refused, including after a redirect.

## Rate limiting
Research requests are limited per user per minute. Sign-in attempts are limited per client address to slow down password guessing. A limited caller receives status 429 with a Retry-After header.

## Cached data
Search results and parsed pages are kept in memory for 15 minutes and are never shared between users.
