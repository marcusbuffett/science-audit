#!/usr/bin/env node
import { startStdioServer } from '../src/server.js'

startStdioServer({
  baseUrl: process.env.AUDIT_SCIENCE_BASE_URL || 'https://audit.science',
})
