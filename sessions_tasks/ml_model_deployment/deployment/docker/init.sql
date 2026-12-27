-- Создаем отдельную роль API без прав изменения схемы
\getenv app_password SCORING_PASSWORD
CREATE ROLE scoring_api LOGIN PASSWORD :'app_password';
GRANT CONNECT ON DATABASE scoring TO scoring_api;
GRANT USAGE ON SCHEMA public TO scoring_api;
