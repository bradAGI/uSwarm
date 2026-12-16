// Private groups: making, joining and leaving them, inviting and removing members, and the models
// shared with each. Commands a view hands to sendRequest (./node.ts), which takes the node's state
// from the answer when it carries one and returns the answer either way (an invite, a new group).
export {
  createGroup,
  inviteToGroup,
  joinGroup,
  leaveGroup,
  putGroupModels,
  removeGroupMember,
} from '../../node-api/client.ts';
