-- pg_cron runs in UTC. Only one of the two UTC slots maps to 8:45 a.m. Pacific.
select cron.schedule(
  'ratings-watchdog',
  '45 15,16 * * *',
  $job$
  select net.http_post(
    url := project.decrypted_secret || '/functions/v1/ratings-watchdog',
    headers := jsonb_build_object('x-ratings-watchdog-key', auth.decrypted_secret),
    timeout_milliseconds := 45000
  )
  from vault.decrypted_secrets as project
  cross join vault.decrypted_secrets as auth
  where project.name = 'ratings_watchdog_project_url'
    and auth.name = 'ratings_watchdog_http_secret'
    and extract(hour from now() at time zone 'America/Los_Angeles') = 8;
  $job$
);
